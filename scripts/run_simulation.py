import carla
import random
import time
import os
import weakref

def save_image(image, output_dir, is_mask=False):
    """Callback function to save frames from cameras"""
    # Save only every 10th frame to avoid overloading HDD and CPU (for 1080p)
    if image.frame % 10 != 0:
        return
        
    if is_mask:
        # For masks ONLY PNG without quality loss (otherwise artifacts will break car IDs)
        filename = os.path.join(output_dir, f"{image.frame}.png")
        image.save_to_disk(filename, carla.ColorConverter.Raw)
    else:
        # For regular images JPEG compresses MUCH faster than PNG, offloading CPU!
        filename = os.path.join(output_dir, f"{image.frame}.jpg")
        image.save_to_disk(filename)
        
    if not is_mask:
        print(f"Saved frame: {os.path.basename(filename)}")

def main():
    print("Connecting to CARLA server...")
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    world = client.get_world()

    # === SYNCHRONOUS MODE (CARLA BUG FIX) ===
    # Enable synchronous mode for perfect physics and traffic
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05 # 20 FPS
    world.apply_settings(settings)
    
    # === TRAFFIC MANAGER ===
    # Single manager for all cars (traffic and Tesla)
    tm_port = 8050
    traffic_manager = client.get_trafficmanager(tm_port)
    traffic_manager.set_synchronous_mode(True)
    traffic_manager.set_global_distance_to_leading_vehicle(2.5) # Distance between cars

    blueprint_library = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    
    actors_to_destroy = []
    
    # === 1. SPAWN TRAFFIC (50 cars) ===
    # 2. Setup Traffic Manager (WITH AUTO PORT SEARCH)
    tm_port = 8000
    while True:
        try:
            traffic_manager = client.get_trafficmanager(tm_port)
            traffic_manager.set_synchronous_mode(True)
            break
        except RuntimeError as e:
            if "bind error" in str(e):
                print(f"Port {tm_port} is busy with zombie process, trying {tm_port + 1}...")
                tm_port += 1
            else:
                raise e
                
    traffic_manager.global_percentage_speed_difference(30.0)
    # PREVENT ACCIDENTS: keep minimum 3 meters distance
    traffic_manager.set_global_distance_to_leading_vehicle(3.0)
    # AUTO-CLEAR TRAFFIC JAMS: if cars are stuck (standing long), TM teleports them
    traffic_manager.set_respawn_dormant_vehicles(True)
    
    # 3. Spawn traffic cars
    spawn_points = world.get_map().get_spawn_points()
    blueprints = world.get_blueprint_library().filter('vehicle.*')
    
    # Keep only regular cars (remove bikes and motorcycles, they often fall)
    blueprints = [bp for bp in blueprints if int(bp.get_attribute('number_of_wheels')) == 4]
    
    spawned_vehicles = 0
    actors_to_destroy = []
    
    print("Spawning 50 traffic cars...")
    for spawn_point in spawn_points:
        if spawned_vehicles >= 50:
            break
        bp = random.choice(blueprints)
        vehicle = world.try_spawn_actor(bp, spawn_point)
        if vehicle is not None:
            vehicle.set_autopilot(True, tm_port)
            actors_to_destroy.append(vehicle)
            spawned_vehicles += 1
            
    print(f"Successfully spawned {spawned_vehicles} traffic cars.")
    
    # 4. Spawn our Tesla with cameras
    tesla_bp = blueprint_library.find("vehicle.tesla.model3")
    tesla_bp.set_attribute("role_name", "hero")
    
    print("Looking for a spot for Tesla...")
    tesla = None
    while tesla is None:
        tesla_spawn_point = random.choice(spawn_points)
        tesla = world.try_spawn_actor(tesla_bp, tesla_spawn_point)
    
    actors_to_destroy.append(tesla)
    print("Tesla spawned!")
    
    # 3.1 RGB Camera (for YOLO images)
    camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
    rgb_bp = blueprint_library.find("sensor.camera.rgb")
    rgb_bp.set_attribute("image_size_x", "1920") # Return honest quality
    rgb_bp.set_attribute("image_size_y", "1080")
    rgb_bp.set_attribute("fov", "110")
    rgb_camera = world.spawn_actor(rgb_bp, camera_transform, attach_to=tesla)
    actors_to_destroy.append(rgb_camera)
    
    # 3.2 Segmentation Camera (Instance Segmentation) for perfect boxes
    mask_bp = blueprint_library.find("sensor.camera.instance_segmentation")
    mask_bp.set_attribute("image_size_x", "1920")
    mask_bp.set_attribute("image_size_y", "1080")
    mask_bp.set_attribute("fov", "110")
    mask_camera = world.spawn_actor(mask_bp, camera_transform, attach_to=tesla)
    actors_to_destroy.append(mask_camera)
    
    print("RGB and Segmentation cameras installed on Tesla!")
    
    # Create folder structure for dataset
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    images_dir = os.path.join(base_dir, "images")
    masks_dir = os.path.join(base_dir, "masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    
    # Create queue for synchronous frame receiving from server
    import queue
    import concurrent.futures
    image_queue = queue.Queue()
    
    # Thread pool for BACKGROUND saving of images to disk!
    # This completely offloads main loop from I/O blocking
    save_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    
    def background_save(image, filename, is_mask):
        if is_mask:
            image.save_to_disk(filename, carla.ColorConverter.Raw)
        else:
            image.save_to_disk(filename)
            print(f"Saved frame: {os.path.basename(filename)}")
            
    # Subscribe cameras to add frames to queue
    rgb_camera.listen(lambda image: image_queue.put(('rgb', image)))
    mask_camera.listen(lambda image: image_queue.put(('mask', image)))
    
    # Enable Tesla autopilot through THE SAME Traffic Manager
    tesla.set_autopilot(True, tm_port)

    # === MAIN LOOP (SYNCHRONOUS) ===
    try:
        print("\nAll set! Simulation started. Press Ctrl+C to exit.")
        while True:
            # Move server time forward by 1 frame
            world.tick() 
            
            # Wait for frames from BOTH cameras exactly for this tick
            for _ in range(2):
                cam_type, image = image_queue.get()
                
                # Save every 10th frame
                if image.frame % 10 != 0:
                    continue
                    
                if cam_type == 'rgb':
                    filename = os.path.join(images_dir, f"{image.frame}.jpg")
                    save_executor.submit(background_save, image, filename, False)
                else:
                    filename = os.path.join(masks_dir, f"{image.frame}.png")
                    save_executor.submit(background_save, image, filename, True)
                    
    except KeyboardInterrupt:
        print("\nStopping simulation...")
    finally:
        save_executor.shutdown(wait=False)
        print("Returning to asynchronous server mode...")
        settings = world.get_settings()
        settings.synchronous_mode = False
        world.apply_settings(settings)
        
        print("Destroying cars and sensors...")
        client.apply_batch([carla.command.DestroyActor(x) for x in actors_to_destroy])
        print("Cleanup finished!")

if __name__ == "__main__":
    main()
