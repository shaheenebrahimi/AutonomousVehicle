import numpy as np
import random

def circle_line_intersection(circle_center, circle_radius, line_pt_1, line_pt_2, full_line=True, tangent_tol=1e-9):
    '''Find the points at which a circle intersects a line-segment (0, 1, or 2 points)'''

    (p1_x, p1_y), (p2_x, p2_y), (c_x, c_y) = line_pt_1, line_pt_2, circle_center
    (x1, y1), (x2, y2), = (p1_x - c_x, p1_y - c_y), (p2_x - c_x, p2_y - c_y)
    dx, dy = (x2 - x1), (y2 - y1)
    dr = (dx**2 + dy**2)**.5
    big_d = x1 * y2 - x2 * y1
    discriminant = circle_radius**2 * dr**2 - big_d**2

    if discriminant < 0:
        return []
    else:
        intersections = [(c_x + (big_d * dy + sign * (-1 if dy < 0 else 1) * dx * discriminant**.5) / dr**2,
                         c_y + (-big_d * dx + sign * abs(dy) * discriminant**.5) / dr**2)
                         for sign in ((-1, 1) if dy < 0 else (-1, 1))]
        if not full_line:
            fraction_along_segment = [(x_i - p1_x) / dx if abs(dx) > abs(dy) else (y_i - p1_y) / dy for x_i, y_i in intersections]
            intersections = [pt for pt, frac in zip(intersections, fraction_along_segment) if 0 <= frac <= 1]

        if len(intersections) == 2 and abs(discriminant) <= tangent_tol:
            return [intersections[0]]
        else:
            return intersections

def get_target_point(lookahead, polyline):
    """Determines the target point for the pure pursuit controller"""
    intersections = []
    for j in range(len(polyline) - 1):
        pt_1 = polyline[j]
        pt_2 = polyline[j+1]
        intersections += circle_line_intersection((0, 0), lookahead, pt_1, pt_2, full_line=False)
    filtered = [p for p in intersections if p[0] > 0]
    if len(filtered) == 0:
        return None
    return filtered[0]
