
import numpy as np

def get_intrinsic_matrix(fov_degree, image_width, image_height):
    '''Returns intrinsic matrix K, which maps camera position vector to pixels'''
    fov_radian = fov_degree * np.pi/180
    alpha = (image_width/2.0) / np.tan(fov_radian / 2.0)
    u_0 = image_width / 2.0
    v_0 = image_height / 2.0
    return np.array([[alpha, 0, u_0],
                     [0, alpha, v_0],
                     [0, 0, 1.0]])

def project_polyline(polyline_world, world_to_cam, K):
    '''Returns pixel array representation of polyline'''
    x, y, z = polyline_world[:,0], polyline_world[:,1], polyline_world[:,2]
    world_matrix = np.stack((x, y, z, np.ones_like(x)))
    projection_matrix = K @ world_to_cam[:3,:]
    uv_projection = (projection_matrix @ world_matrix).T
    u = uv_projection[:,0] / uv_projection[:,2]
    v = uv_projection[:,1] / uv_projection[:,2]
    return np.stack((u,v)).T

class CameraGeometry(object):
    def __init__(self, height=1.3, pitch_degree=5, image_width=1024, image_height=512, fov_degree=45):
        self.height = height
        self.pitch_degree = pitch_degree
        self.image_width = image_width
        self.image_height = image_height
        self.fov_degree = fov_degree

        self.instrinsic_matrix = get_intrinsic_matrix(fov_degree, image_width, image_height)
        self.inverse_intrinsic_matrix = np.linalg.inv(self.instrinsic_matrix)

        pitch = pitch_degree * np.pi/100
        cos_pitch, sin_pitch = np.cos(pitch), np.sin(pitch)
        self.rotation_cam_to_road = np.array([[1, 0, 0],
                                              [0, cos_pitch, sin_pitch],
                                              [0, -sin_pitch, cos_pitch]])
        self.translation_cam_to_road = np.array([0, -self.height, 0])
        self.trans_cam_to_road = np.eye(4)
        self.trans_cam_to_road[0:3,0:3] = self.rotation_cam_to_road
        self.trans_cam_to_road[0:3,3] = self.translation_cam_to_road

        self.road_normal_cam = self.rotation_cam_to_road.T @ np.array([0,1,0])

    def camframe_to_roadframe(self, cam_frame):
        return self.rotation_cam_to_road @ cam_frame + self.translation_cam_to_road

    def uv_to_road_camframe(self, u, v):
        uv_matrix = np.array([u, v, 1])
        k_inverse_uv_matrix = self.inverse_intrinsic_matrix @ uv_matrix
        denominator = self.road_normal_cam.dot(k_inverse_uv_matrix)
        return self.height * k_inverse_uv_matrix / denominator

    def uv_to_road_roadframe(self, u, v):
        road_camframe = self.uv_to_road_camframe(u, v)
        return self.camframe_to_roadframe(road_camframe)

    def uv_to_road_roadframe_iso(self, u, v):
        X, Y, Z = self.uv_to_road_roadframe(u, v)
        return np.array([Z, -X, -Y])

    def precompute_grid(self, dist=60):
        cut_v = int(self.compute_minimum_v(dist=dist) + 1)
        xy = []
        for v in range(cut_v, self.image_height):
            for u in range(self.image_width):
                X, Y, Z = self.uv_to_road_roadframe_iso(u, v)
                xy.append(np.array([X, Y]))
        xy = np.array(xy)
        return cut_v, xy

    def compute_minimum_v(self, dist):
        '''Find cut_v such that v < cut_v are irrelevant for polynomial fitting'''
        trans_road_to_cam = np.linalg.inv(self.trans_cam_to_road)
        point = trans_road_to_cam @ np.array([0, 0, dist, 1])
        uv_vector = self.instrinsic_matrix @ point[:3]
        uv_vector /= uv_vector[2]
        cut_v = uv_vector[1]
        return cut_v