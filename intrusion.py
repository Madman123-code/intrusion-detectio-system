def is_inside_zone(bbox, zone):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    return zone[0][0] < cx < zone[2][0] and zone[0][1] < cy < zone[2][1]


def check_intrusion(detections, zone):
    alerts = []

    for obj in detections:
        if is_inside_zone(obj["bbox"], zone):
            alerts.append(f"{obj['label']} in restricted zone!")

    return alerts