"""Render synchronized source footage and its estimated pose."""

import math

import cv2
import imageio_ffmpeg
import numpy as np


TORSO = ((11, 12), (11, 23), (12, 24), (23, 24), (0, 1), (1, 2), (2, 3), (3, 7),
         (0, 4), (4, 5), (5, 6), (6, 8), (9, 10))
LEFT = ((11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
        (23, 25), (25, 27), (27, 29), (29, 31), (27, 31))
RIGHT = ((12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
         (24, 26), (26, 28), (28, 30), (30, 32), (28, 32))


def draw_axes(canvas):
    height, width = canvas.shape[:2]
    origin = (24, height - 23)
    for x in range(origin[0], width, 36):
        cv2.line(canvas, (x, 12), (x, origin[1]), (49, 40, 33), 1)
    for y in range(origin[1], 10, -36):
        cv2.line(canvas, (origin[0], y), (width-12, y), (49, 40, 33), 1)
    cv2.arrowedLine(canvas, origin, (width-18, origin[1]), (145, 153, 170), 1, cv2.LINE_AA, tipLength=0.025)
    cv2.arrowedLine(canvas, origin, (origin[0], 15), (145, 153, 170), 1, cv2.LINE_AA, tipLength=0.035)
    cv2.putText(canvas, "X", (width-23, height-7), cv2.FONT_HERSHEY_SIMPLEX, .43, (185, 192, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Y", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .43, (185, 192, 210), 1, cv2.LINE_AA)


def draw_pose(canvas, landmarks, width, height):
    points = [
        (round(x * (width - 1)), round(y * (height - 1)))
        if math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1
        else None
        for x, y in (point if point is not None else (math.nan, math.nan) for point in landmarks)
    ]
    for edges, color in [(TORSO, (205, 217, 238)), (LEFT, (207, 222, 69)), (RIGHT, (84, 172, 255))]:
        for a, b in edges:
            if points[a] is not None and points[b] is not None:
                cv2.line(canvas, points[a], points[b], color, 3, cv2.LINE_AA)
    for index, point in enumerate(points):
        if point is not None:
            color = (69, 223, 255) if index in (29, 30, 31, 32) else (231, 231, 242)
            cv2.circle(canvas, point, 3 if index >= 11 else 2, color, -1, cv2.LINE_AA)


def image_landmarks(result):
    if not result.pose_landmarks:
        return None
    return [
        (point.x, point.y) if min(point.visibility, point.presence) >= 0.5 else None
        for point in result.pose_landmarks[0]
    ]


def write_comparison(source, destination, backend, fps, track, *, stride=None):
    capture = cv2.VideoCapture(str(source), backend)
    writer = None
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Не удалось открыть видео повторно для просмотра скелета.")
        source_height, source_width = frame.shape[:2]
        panel_width, panel_height = 384, 288
        scale = min(panel_width / source_width, panel_height / source_height)
        width = max(2, round(source_width * scale))
        height = max(2, round(source_height * scale))
        x = (panel_width - width) // 2
        y = (panel_height - height) // 2
        stride = stride or max(1, round(fps / 30))
        writer = imageio_ffmpeg.write_frames(
            str(destination), (2 * panel_width, panel_height), fps=fps / stride, codec="libx264",
            pix_fmt_in="bgr24", pix_fmt_out="yuv420p", macro_block_size=2,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
        background = np.full((panel_height, 2 * panel_width, 3), (30, 23, 17), dtype=np.uint8)
        draw_axes(background[:, panel_width:])
        background[:, panel_width-1:panel_width+1] = (85, 76, 64)
        index = 0
        while ok:
            if index % stride == 0:
                canvas = background.copy()
                canvas[y:y+height, x:x+width] = cv2.resize(
                    frame, (width, height), interpolation=cv2.INTER_AREA
                )
                if track.get(index) is not None:
                    skeleton = canvas[y:y+height, panel_width+x:panel_width+x+width]
                    draw_pose(skeleton, track[index], width, height)
                writer.send(canvas)
            ok, frame = capture.read()
            index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.close()
