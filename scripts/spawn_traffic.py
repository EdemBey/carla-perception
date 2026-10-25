import carla
import random
import time

def main():
    print("Connecting to CARLA server...")
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    world = client.get_world()

    # FORCED RESET TO BASIC ASYNCHRONOUS MODE
    settings = world.get_settings()
    settings.synchronous_mode = False
    world.apply_settings(settings)
    
    tm_port = 8050
    traffic_manager = client.get_trafficmanager(tm_port)
    traffic_manager.set_synchronous_mode(False)
    
    # Only distance, no other workarounds
    traffic_manager.set_global_distance_to_leading_vehicle(2.5)
    
    blueprint_library = world.get_blueprint_library()
    vehicle_bps = blueprint_library.filter("vehicle.*")
    vehicle_bps = [x for x in vehicle_bps if int(x.get_attribute("number_of_wheels")) == 4]
    
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    
    print("Spawning 30 cars (basic algorithm)...")
    spawned_vehicles = []
    
    for i in range(min(30, len(spawn_points))):
        bp = random.choice(vehicle_bps)
        if bp.has_attribute("color"):
            color = random.choice(bp.get_attribute("color").recommended_values)
            bp.set_attribute("color", color)
            
        vehicle = world.try_spawn_actor(bp, spawn_points[i])
        if vehicle is not None:
            vehicle.set_autopilot(True, tm_port)
            spawned_vehicles.append(vehicle)
            
    print(f"Successfully spawned {len(spawned_vehicles)} cars on autopilot!")
    
    try:
        print("Cars are driving around the city (Asynchronous basic mode)! Press Ctrl+C to exit.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nDestroying cars from the map...")
        client.apply_batch([carla.command.DestroyActor(x) for x in spawned_vehicles])
        print("Done!")

if __name__ == "__main__":
    main()
