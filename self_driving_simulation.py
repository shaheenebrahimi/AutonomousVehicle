import glob
import os
import sys

try:
    sys.path.append(glob.glob('C:/Users/shahe/Documents/CARLA_0.9.11/WindowsNoEditor/PythonAPI/carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
import random
from pathlib import Path
import numpy as np
import pygame
from simulation_utilities.geometry_util import dist_point_linestring
from simulation_utilities.carla_util import carla_vec_to_np_array, carla_img_to_array, CarlaSyncMode, find_weather_presets, draw_image, get_font, should_quit
import argparse

save_gif = False

if save_gif:
    import atexit
    import imageio
    images = []
    atexit.register(lambda: imageio.mimsave('control.gif', images, fps=30))

def get_trajectory_from_lane_detector(ld, image):
    '''Get lane boundaries using the lane detector'''
    image_arr = carla_img_to_array(image)
    poly_left, poly_right = ld.detect_and_fit(image_arr)
    x = np.arange(-2, 60, 1.0)
    y = -0.5 * (poly_left(x) + poly_right(x))
    x += 0.5
    traj = np.stack((x, y)).T
    return traj

def get_trajectory_from_map(m, vehicle):
    waypoint = m.get_waypoint(vehicle.get_transform().location)
    waypoints = [waypoint]
    for _ in range(20):
        next_waypoint = waypoint.next(1.0)
        if len(next_waypoint) > 0:
            waypoint = sorted(next_waypoint, key=lambda x: x.id)[0]
        waypoints.append(waypoint)
    traj = np.array([np.array([*carla_vec_to_np_array(x.transform.location), 1.0]) for x in waypoints]).T
    trans_matrix_world_to_vehicle = np.array(vehicle.get_transform().get_inverse_matrix())
    traj = trans_matrix_world_to_vehicle @ traj
    traj = traj.T
    traj = traj[:, :2]
    return traj

def send_control(vehicle, throttle, steer, brake, hand_brake=False, reverse=False):
    throttle = np.clip(throttle, 0.0, 1.0)
    steer = np.clip(steer, -1.0, 1.0)
    brake = np.clip(brake, 0.0, 1.0)
    control = carla.VehicleControl(throttle, steer, brake, hand_brake, reverse)
    vehicle.apply_control(control)

def main(use_ld=False, ex=False):
    from lane_detection.lane_detector import LaneDetector
    from lane_detection.camera_geometry import CameraGeometry
    from vehicle_control.pure_pursuit import PurePursuitPID

    pygame.init()
    display = pygame.display.set_mode((800,600), pygame.HWSURFACE | pygame.DOUBLEBUF)
    clock = pygame.time.Clock()
    font = get_font()

    client = carla.Client('localhost', 2000)
    client.set_timeout(80.0)
    client.load_world('Town04')
    world = client.get_world()
    weather_presets = find_weather_presets()
    world.set_weather(weather_presets[3][0])

    controller = PurePursuitPID()
    actor_list = []

    try:
        m = world.get_map()

        blueprint_library = world.get_blueprint_library()
        vehicle_bp = random.choice(blueprint_library.filter('vehicle.mercedes-benz.coupe'))
        vehicle_bp.set_attribute('color', '0,0,0')
        vehicle = world.spawn_actor(vehicle_bp, m.get_spawn_points()[90])
        actor_list.append(vehicle)

        camera_bp =blueprint_library.find('sensor.camera.rgb')
        camera_rgb = world.spawn_actor(camera_bp,
                                       carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-15)),
                                       attach_to=vehicle)
        actor_list.append(camera_rgb)
        sensors = [camera_rgb]

        if use_ld:
            cg = CameraGeometry()
            if not ex:
                ld = LaneDetector(model_path=Path("lane_detection/best_model_multi_dice_loss.pth").absolute())
            else:
                ld = LaneDetector()
            cam_windshield_transform = carla.Transform(carla.Location(x=0.5, z=cg.height), carla.Rotation(pitch=-1*cg.pitch_degree))
            fov = cg.fov_degree

            camera_bp.set_attribute('image_size_x', str(cg.image_width))
            camera_bp.set_attribute('image_size_y', str(cg.image_height))
            camera_bp.set_attribute('fov', str(fov))
            camera_windshield = world.spawn_actor(camera_bp, cam_windshield_transform, attach_to=vehicle)
            actor_list.append(camera_windshield)
            sensors.append(camera_windshield)

        frame = 0
        max_error = 0
        FPS = 30

        with CarlaSyncMode(world, *sensors, fps=FPS) as sync_mode:

            while True:

                if should_quit():
                    return

                clock.tick()
                tick_response = sync_mode.tick(timeout=2.0)

                if use_ld:
                    snapshot, image_rgb, image_windshield = tick_response
                    traj = get_trajectory_from_lane_detector(ld, image_windshield)
                else:
                    snapshot, image_rgb = tick_response
                    traj = get_trajectory_from_map(m, vehicle)

                velocity = carla_vec_to_np_array(vehicle.get_velocity())
                forward = carla_vec_to_np_array(vehicle.get_transform().get_forward_vector())
                right = carla_vec_to_np_array(vehicle.get_transform().get_right_vector())
                up = carla_vec_to_np_array(vehicle.get_transform().get_up_vector())
                v_x = velocity.dot(forward)
                v_y = velocity.dot(right)
                v_z = velocity.dot(up)
                angular_vel = carla_vec_to_np_array(vehicle.get_angular_velocity())
                w = angular_vel.dot(up)
                speed = np.linalg.norm(velocity)

                print("vx vy vz w {:.2f} {:.2f} {:.2f} {:.5f}".format(v_x,v_y,v_z,w))

                throttle, steer = controller.get_control(traj, speed, desired_speed=25, dt=1.0/FPS) #TOFIX: focus attention
                send_control(vehicle, throttle, steer, 0)

                fps = round(1.0 / snapshot.timestamp.delta_seconds)
                dist = dist_point_linestring(np.array([0, 0]), traj)
                cross_track_error = int(dist*100)
                max_error = max(max_error, cross_track_error)

                draw_image(display, image_rgb)
                display.blit(font.render('     FPS % 5d ' % clock.get_fps(), True, (255, 255, 255)), (8, 10))
                display.blit(font.render('     Speed: {:.2f} m/s'.format(speed), True, (255, 255, 255)), (8, 28))
                display.blit(font.render('     Cross track error: {:03d} cm'.format(cross_track_error), True, (255, 255, 255)), (8, 46))
                pygame.display.flip()

                frame += 1
                if save_gif and frame > 1000:
                    imgdata = pygame.surfarray.array3d(pygame.display.get_surface())
                    imgdata = imgdata.swapaxes(0, 1)
                    if frame < 1200:
                        images.append(imgdata)
    finally:
        print('Destroying actors')
        for actor in actor_list:
            actor.destroy()

        pygame.quit()
        print('Done')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Runs Carla simulation controlled by semantic segmentation and ML')
    parser.add_argument('--ld', action='store_true', help='Use reference trajectory from LD class')
    parser.add_argument('--ex', action='store_true', help='Run code')
    args = parser.parse_args()
    try:
        main(use_ld=args.ld, ex=args.ex)
    except KeyboardInterrupt:
        print('\nCancelled by user')