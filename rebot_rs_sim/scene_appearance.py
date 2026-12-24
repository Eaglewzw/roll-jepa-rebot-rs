"""B601 recording-room appearance for MuJoCo RGB observations.

Only static surfaces use training textures. MuJoCo determines visibility and
renders all moving parts, including the two free blocks and the individual jaws.
"""
from pathlib import Path

import cv2
import mujoco
import numpy as np

TEXTURES = Path(__file__).resolve().parent / "textures"
TABLE_Z = 0.015
# UVC32 mount, with an optical-axis correction fitted from open jaw landmarks.
WRIST_FOVY = 61.50
WRIST_POS = [-0.12028, -0.00867, 0.09585]
WRIST_QUAT = [0.60624973, 0.39258679, -0.36106372, -0.58988971]


def configure_visuals(model):
    """Change visual materials only. Keep the original inertias and collision meshes."""
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.name.startswith("wrist_d405_"):
            geom.group[0] = 4
        if geom.name.startswith("wrist_uvc32_"):
            geom.group[0] = 2
            model.mat_rgba[geom.matid[0], 3] = 1
    # The dataset shows dark carriages at the finger roots.
    for side in ("left", "right"):
        ids = model.geom_dataid == model.mesh("cnc_" + side).id
        model.geom_matid[ids] = model.mat("rs_motor_black_mat").id
    for name, rgb, spec, gloss in [
        ("rs_motor_black_mat", (.145, .14, .17), .42, .42),
        ("rs_pla_black_mat", (.098, .095, .121), .18, .33),
        ("rs_anodized_silver_mat", (.68, .73, .78), .68, .53),
        ("rs_seeed_green_mat", (.76, .85, .42), .28, .40),
        ("wrist_uvc32_camera_link_0_0_mat", (.24, .25, .30), .22, .37),
    ]:
        mat = model.mat(name)
        mat.rgba[:3] = rgb
        mat.specular[0] = spec
        mat.shininess[0] = gloss


def _texture(name):
    path = TEXTURES / f"{name}.png"
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Missing scene texture {path}. Run build_scene_textures.py.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _projection(pos, rotation, fovy, size):
    w, h = size
    f = .5 * h / np.tan(np.deg2rad(fovy * .5))
    intrinsic = np.array([[f, 0, -w / 2], [0, -f, -h / 2], [0, 0, -1.]])
    matrix = intrinsic @ rotation.reshape(3, 3).T
    return np.column_stack((matrix, -matrix @ pos))


def _plane(projection, axis, offset):
    """Homography from two metric coordinates on an axis-aligned plane to pixels."""
    other = [i for i in range(3) if i != axis]
    return np.column_stack((projection[:, other], projection[:, 3] + offset * projection[:, axis]))


class RecordingRoom:
    def __init__(self, model, size, profile):
        self.size = size
        self.wrist_option = mujoco.MjvOption()
        self.wrist_option.geomgroup[2] = 0  # Do not look through the camera housing.
        self.board_id = model.geom("wrist_uvc32_camera_link_0_0").id
        self.main = cv2.resize(_texture("main_" + profile), size, interpolation=cv2.INTER_AREA)
        self.window = _texture("window" if profile == "early" else "window_late")
        # World pose of wrist_rgb at the window reference frame. The window
        # stays fixed as the camera moves, including when fovy is overridden.
        home = mujoco.MjData(model)
        home_pose = ([.098, 45.051, 43.748, -.119, .097, .004] if profile == "early"
                     else [.391, 44.946, 43.816, -.114, .031, .143])
        home.qpos[:6] = np.deg2rad(home_pose)
        mujoco.mj_forward(model, home)
        cam = home.cam("wrist_rgb")
        reference = _projection(cam.xpos, cam.xmat, WRIST_FOVY, (640, 480))
        self.window_to_world = np.linalg.inv(_plane(reference, 0, .815))

        # Map the wood grain to a world-fixed 0.76 x 1.90 m tabletop, with
        # diffuse light from the window and a warm falloff near the robot.
        grain = _texture("oak_grain")
        wood = np.tile(grain, (3, 5, 1))[:1140, :2850].astype(np.float32)
        x = np.linspace(-.20, .56, len(wood))[:, None, None]
        spill = np.exp((x - .56) / .064)
        wood += spill * [55, 76, 102]
        self.wood = np.clip(wood, 0, 255).astype(np.uint8)
        # The wrist camera has a warmer white balance than the main camera.
        self.wood = np.clip(self.wood.astype(np.float32) * [1.06, .995, .95], 0, 255).astype(np.uint8)
        self.wood_to_world = np.array([[0, 1/1500, -.20], [1/1500, 0, -.66], [0, 0, 1]])
        self.table = model.geom("table_top").id
        self.board = model.geom("window_white_board").id
        self.blocks = [model.body(f"{key}_block").id for key in ("src", "tgt")]
        # An explicit lookup avoids dependence on geom order, including the
        # -1 background ID returned by the segmentation renderer.
        self.dynamic = np.zeros(model.ngeom + 1, bool)
        self.dynamic[:-1] = np.isin(model.geom_bodyid, self.blocks) | (
            model.body_rootid[model.geom_bodyid] == model.body("base_link").id
        )
        self.finger_ids = []
        for side in ("left", "right"):
            mesh = model.mesh("pla_" + side).id
            body = model.body("gripper_" + side).id
            geom = np.flatnonzero((model.geom_dataid == mesh) & (model.geom_bodyid == body))[0]
            self.finger_ids.append((body, int(geom)))

    def _finger_ribs(self, scene, data):
        # Shallow ribs on the sloping PLA surfaces, in gripper coordinates.
        # Visual scene geoms only. Use the parent finger's segmentation ID.
        tcp = data.site("tcp")
        for sign, (body, gid) in zip((-1, 1), self.finger_ids):
            jaw = data.body(body).xpos
            basis = tcp.xmat.reshape(3, 3)
            # Directional window light on the outward-facing edges of each jaw.
            facing = np.clip(.5 + sign * basis[0, 1], 0., 1.)
            rib_color = [.25 + .50*facing, .26 + .46*facing, .31 + .39*facing, 1.]
            for mm in range(6, 56, 4):
                start = np.array([41.939 - mm, 0, 1.05 + .3155 * mm])
                end = start + [3.5, sign * min(mm - 4, 10.5), -1.10]
                self._rod(scene, gid, jaw + basis @ (start * .001), jaw + basis @ (end * .001),
                          .00105, rib_color)
            for edge in (0., 10.5):
                start = np.array([36., sign * edge, 3.0])
                end = np.array([-15., sign * edge, 19.1])
                self._rod(scene, gid, jaw + basis @ (start * .001), jaw + basis @ (end * .001),
                          .001, rib_color)

    def _camera_cable(self, scene, data):
        # Short service loop anchored to the wrist PCB and motor.
        tcp = data.site("tcp")
        controls = np.array([[-.12, 0., .12], [-.24, 0., .205],
                             [-.25, -.065, .13], [-.23, -.03, .043]])
        t = np.linspace(0, 1, 15)[:, None]
        weights = np.hstack(((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3))
        curve = tcp.xpos + weights @ controls @ tcp.xmat.reshape(3, 3).T
        for start, end in zip(curve, curve[1:]):
            self._rod(scene, self.board_id, start, end, .002, [.14, .13, .15, 1])

    @staticmethod
    def _rod(scene, gid, start, end, radius, rgba):
        geom = scene.geoms[scene.ngeom]
        kind = mujoco.mjtGeom.mjGEOM_CAPSULE
        mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array(rgba, np.float32))
        mujoco.mjv_connector(geom, kind, radius, start, end)
        geom.objtype, geom.objid, geom.segid = mujoco.mjtObj.mjOBJ_GEOM, gid, scene.ngeom
        scene.ngeom += 1

    def _shadows(self, data, table_to_image):
        """Soft contact and cast shadows. Project the same shadow field into both views."""
        # 2 mm texels. Blur width grows with caster height above the table.
        shadow = np.zeros((380, 950), np.uint8)
        for body, radius, opacity in [
            (self.blocks[0], .024, 177), (self.blocks[1], .024, 177),
            (self.finger_ids[0][0], .046, 115), (self.finger_ids[1][0], .046, 115),
        ]:
            x, y, z = data.xpos[body]
            dz = max(0., z - TABLE_Z - .0175)
            sigma = radius + .42 * dz
            strength = opacity * (radius / sigma) ** 1.25
            if strength < 2 or z < TABLE_Z:
                continue
            centre = (int((y + .66) * 500), int((x + .20 - .86 * (z - TABLE_Z)) * 500))
            layer = np.zeros_like(shadow)
            cv2.circle(layer, centre, max(1, int(500 * sigma)), round(strength), -1, cv2.LINE_AA)
            cv2.max(shadow, layer, dst=shadow)
        shadow = cv2.GaussianBlur(shadow, (31, 31), 6)
        mapping = table_to_image @ np.array([[0, .002, -.20], [.002, 0, -.66], [0, 0, 1]])
        return cv2.warpPerspective(shadow, mapping, self.size)

    def render(self, renderer, data, camera):
        wrist = camera == "wrist_rgb"
        renderer.update_scene(data, camera=camera, scene_option=self.wrist_option if wrist else None)
        if not wrist:
            self._camera_cable(renderer.scene, data)
        self._finger_ribs(renderer.scene, data)
        rgb = renderer.render()
        renderer.enable_segmentation_rendering()
        try:
            ids = renderer.render()[:, :, 0]
        finally:
            renderer.disable_segmentation_rendering()
        cam = data.cam(camera)
        projection = _projection(cam.xpos, cam.xmat, renderer.model.cam(camera).fovy[0], self.size)
        table_map = _plane(projection, 2, TABLE_Z)
        mask = self.dynamic[ids]
        if wrist:
            window_map = _plane(projection, 0, .815) @ self.window_to_world
            bg = cv2.warpPerspective(self.window, window_map, self.size, borderMode=cv2.BORDER_REFLECT)
            table = cv2.warpPerspective(self.wood, table_map @ self.wood_to_world, self.size,
                                        borderMode=cv2.BORDER_REFLECT)
            cv2.copyTo(table, (ids == self.table).astype(np.uint8), bg)
            bg[ids == self.board] = [207, 217, 225]
            # The far edge of the table receives more diffuse skylight.
            cam_x = data.site("tcp").xpos[0]
            exposure = float(np.clip((cam_x - .23) / .25, 0, 1))
            gain = np.array([.96, .985, 1.02]) + exposure * np.array([.052, .095, .12])
            bg = cv2.transform(bg, np.diag(gain))
        else:
            bg = self.main.copy()
        shadow = self._shadows(data, table_map)
        shadow[ids != self.table] = 0
        bg = cv2.multiply(bg, cv2.cvtColor(255 - shadow, cv2.COLOR_GRAY2RGB), scale=1/255)
        cv2.copyTo(rgb, mask.astype(np.uint8), bg)
        # Match the optical edge spread before the deployment resize.
        optics = cv2.GaussianBlur(bg, (5, 5), 0.82 * self.size[1] / 480)
        return cv2.GaussianBlur(optics, (9, 9), self.size[0] / 420)
