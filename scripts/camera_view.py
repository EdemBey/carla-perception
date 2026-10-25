import carla
import time
import os
import random

def save_image(image, output_dir):
    # Save every 10th frame
    if image.frame % 10 == 0:
        image.save_to_disk(os.path.join(output_dir, f"{image.frame:06d}.png"))
        print(f"Saved frame: {image.frame:06d}.png")

def main():
    print("Connecting to CARLA server...")
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    
    # Folder to save frames (save directly to scripts folder so they appear on Mac immediately!)
    output_dir = "scripts/output_frames"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    blueprint_library = world.get_blueprint_library()
    
    # Spawn a cool car (Tesla Model 3)
    vehicle_bp = blueprint_library.find('vehicle.tesla.model3')
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    
    print("Looking for a free spot on the road for Tesla...")
    vehicle = None
    for spawn_point in spawn_points:
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if vehicle is not None:
            break
            
    if vehicle is None:
        print("Error: all spawn points are occupied by traffic!")
        return

    # Setup RGB camera
    camera_bp = blueprint_library.find('sensor.camera.rgb')
    camera_bp.set_attribute('image_size_x', '1280') # HD resolution
    camera_bp.set_attribute('image_size_y', '720')
    camera_bp.set_attribute('fov', '90')
    
    # Attach camera to the hood of the car
    camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
    
    print("Tesla spawned! Attaching camera to roof and starting recording...")
    camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)
    
    # Subscribe to receive frames from camera
    camera.listen(lambda image: save_image(image, output_dir))
    
    # Enable autopilot for car, but on DIFFERENT port (8051), 
    # to avoid waiting for overloaded TM on port 8050
    tm_port = 8051
    traffic_manager = client.get_trafficmanager(tm_port)
    traffic_manager.set_synchronous_mode(False) # Basic asynchronous
    vehicle.set_autopilot(True, tm_port)
    
    try:
        print(f"Recording frames to {output_dir}... Waiting 10 minutes (600 seconds).")
        time.sleep(600)
    finally:
        print("\nStopping recording and destroying actors...")
        camera.stop()
        camera.destroy()
        vehicle.destroy()
        print("Done! Open output_frames folder on Mac and check the pictures!")

if __name__ == "__main__":
    main()
