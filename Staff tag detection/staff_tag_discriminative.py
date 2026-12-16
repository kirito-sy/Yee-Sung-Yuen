import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# TUNING SETTINGS
 
SEARCH_TOP = 0.24   
SEARCH_BOTTOM = 0.62  
SEARCH_LEFT = 0.30
SEARCH_RIGHT = 0.82

# Badge sizes 
SCALES = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 1.8, 2.0, 2.5, 3.0]

CONFIRM_HITS = 2
STRONG_SCORE = 0.72
WEAK_HITS = 4
MIN_HIT_SPACING = 3
WEAK_MIN_SPAN = 9
CONFIRM_WINDOW = 60
POSITION_TOLERANCE = 0.18
MIN_BINARY_SCORE = 0.65
MIN_BADGE_CONTRAST = 20
STAFF_HOLD_FRAMES = 75

ROTATIONS = range(0, 360, 15)
BASE_DIR = Path(__file__).resolve().parent
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
INTENSITY_WEIGHT = 0.45
GRADIENT_WEIGHT = 0.40
COLOUR_WEIGHT = 0.15
WHITE_THRESHOLD = 135
BLACK_THRESHOLD = 110
MIN_WHITE_RATIO = 0.10
MIN_BLACK_RATIO = 0.05
MIN_CONTRAST = 35
MAX_SATURATION = 100
MIN_INTENSITY_SCORE = 0.35
MIN_GRADIENT_SCORE = 0.25
TOP_CANDIDATES = 5

MIN_TEMPLATE_SIZE = 6

MAX_TRACK_DISTANCE = 80  
MAX_MISSING_FRAMES = 8    

SNAPSHOT_PADDING = 20      
MIN_SNAPSHOT_WIDTH = 380   
MIN_SCORE_IMPROVEMENT = 0.02


def get_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def get_distance(point_a, point_b):
    dx = point_a[0] - point_b[0]
    dy = point_a[1] - point_b[1]
    return (dx * dx + dy * dy) ** 0.5


def features(image):
    gray = CLAHE.apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return gray, cv2.magnitude(gx, gy)


def build_template_rotations(template, profile):
    bank = []
    
    for scale in SCALES:
        w = round(template.shape[1] * scale)
        h = round(template.shape[0] * scale)
        
        if min(w, h) < MIN_TEMPLATE_SIZE:
            continue
        
        resized = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        gray, gradient = features(resized)
        
        for angle in ROTATIONS:
            matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
            nw = int(np.ceil(w*abs(matrix[0,0])+h*abs(matrix[0,1])-1e-8))
            nh = int(np.ceil(w*abs(matrix[0,1])+h*abs(matrix[0,0])-1e-8))
            matrix[0,2] += (nw-w)/2
            matrix[1,2] += (nh-h)/2
            mask = cv2.warpAffine(np.full((h,w),255,np.uint8), matrix, (nw,nh), flags=cv2.INTER_NEAREST)
            g = cv2.warpAffine(gray, matrix, (nw,nh))
            e = cv2.warpAffine(gradient, matrix, (nw,nh))
            
            if np.count_nonzero(mask) < 16 or g[mask>0].std() < 2 or e[mask>0].std() < 2:
                continue
            
            raw = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            raw = cv2.warpAffine(raw, matrix, (nw, nh))
            pixels = raw[mask > 0]
            cutoff = (float(np.percentile(pixels, 20)) + float(np.percentile(pixels, 80))) / 2
            binary = raw >= cutoff
            
            if min(np.mean(binary[mask > 0]), np.mean(~binary[mask > 0])) < .08:
                continue
            
            bank.append((g,e,mask,nw,nh,binary,profile,angle))
            
    return bank


def validate_badge_colour(patch, mask=None):
    if patch.size == 0:
        return 0.0
    
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1]
    valid = mask > 0 if mask is not None else np.ones(gray.shape, dtype=bool)
    pixels = gray[valid]
    
    if pixels.size < 16:
        return 0.0
    
    white_ratio = np.mean(pixels >= WHITE_THRESHOLD)
    black_ratio = np.mean(pixels <= BLACK_THRESHOLD)
    contrast = np.percentile(pixels, 90) - np.percentile(pixels, 10)
    neutral_ratio = np.mean(saturation[valid] <= MAX_SATURATION)
    
    return float(0.40 * min(white_ratio / MIN_WHITE_RATIO, 1.0)
                 + 0.25 * min(black_ratio / MIN_BLACK_RATIO, 1.0)
                 + 0.25 * min(contrast / MIN_CONTRAST, 1.0)
                 + 0.10 * neutral_ratio)

def descriptor(patch):
    gray = cv2.cvtColor(cv2.resize(patch, (20, 12)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    normalized = (gray-gray.mean()) / max(float(gray.std()), 8.)
    return np.concatenate([normalized.ravel()/np.sqrt(gray.size), [gray.mean()/100., gray.std()/40.]]).astype(np.float32)

def reference_vectors(images):
    vectors = []
    
    for image in images:
        for angle in ROTATIONS:
            h,w = image.shape[:2]
            matrix = cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2), angle, 1)
            nw = int(np.ceil(w*abs(matrix[0,0])+h*abs(matrix[0,1])))
            nh = int(np.ceil(w*abs(matrix[0,1])+h*abs(matrix[0,0])))
            matrix[0,2] += (nw-w)/2
            matrix[1,2] += (nh-h)/2
            rotated = cv2.warpAffine(image,matrix,(nw,nh),borderMode=cv2.BORDER_REPLICATE)
            vectors.append(descriptor(rotated))
            
    return np.stack(vectors)


def discriminative_margin(patch, args):
    v = descriptor(patch)
    positive = float(np.min(np.linalg.norm(args.positive_vectors-v,axis=1)))
    negative = float(np.min(np.linalg.norm(args.negative_vectors-v,axis=1)))
    
    return negative-positive

def find_badge(person_crop, person_mask, template_rotations, args):
    height, width = person_crop.shape[:2]
    top, bottom = int(height * SEARCH_TOP), int(height * SEARCH_BOTTOM)
    left, right = int(width * SEARCH_LEFT), int(width * SEARCH_RIGHT)
    area = person_crop[top:bottom, left:right]
    
    if area.size == 0:
        return 0.0, None, None
    
    gray, gradient = features(area)
    body = person_mask[top:bottom, left:right].astype(np.float32)
    best_score, best_location, best_size = 0.0, None, None
    
    for g, e, mask, w, h, binary, profile, angle in template_rotations:
        iw, gw, cw = (0.50, 0.30, 0.20) if profile == "black" else (0.30, 0.60, 0.10)
        if (w > area.shape[1] or h > area.shape[0] or w > width * 0.23 or h > height * 0.15):
            continue
        
        overlap = cv2.matchTemplate(body, (mask > 0).astype(np.float32), cv2.TM_CCORR) / np.count_nonzero(mask)
        
        if not np.any(overlap >= args.mask_overlap):
            continue
        
        intensity = cv2.matchTemplate(gray, g, cv2.TM_CCOEFF_NORMED, mask=mask)
        edges = cv2.matchTemplate(gradient, e, cv2.TM_CCOEFF_NORMED, mask=mask)
        valid = ((overlap >= args.mask_overlap) & np.isfinite(intensity) & np.isfinite(edges)
                 & (intensity >= MIN_INTENSITY_SCORE) & (edges >= MIN_GRADIENT_SCORE)
                 & (abs(intensity) <= 1.001) & (abs(edges) <= 1.001))
        combined = np.full(intensity.shape, -1, np.float32)
        combined[valid] = (iw * intensity[valid]
                           + gw * edges[valid])
        
        for _ in range(TOP_CANDIDATES):
            _, structural_score, _, location = cv2.minMaxLoc(combined)
            
            if structural_score <= 0 or 0.80 * (structural_score + cw) + 0.20 <= best_score:
                break
            
            x, y = location
            patch = area[y:y+h, x:x+w]
            raw = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            valid_pixels = mask > 0
            light = raw[valid_pixels & binary]
            dark = raw[valid_pixels & ~binary]
            contrast = float(light.mean()) - float(dark.mean())
            cutoff = (float(light.mean()) + float(dark.mean())) / 2
            binary_score = .5 * (np.mean(light >= cutoff) + np.mean(dark < cutoff))
            colour_score = validate_badge_colour(patch, mask)
            pattern = min(1.0, max(0.0, (binary_score - 0.5) / max(args.binary_threshold - 0.5, 0.05)))
            contrast_score = float(np.clip(contrast / max(args.min_contrast, 1), 0, 1))
            light_score = min(1.0, float(light.mean()) / max(args.min_light, 1))
            verification = 0.60 * pattern + 0.25 * contrast_score + 0.15 * light_score
            score = min(1.0, 0.80 * (structural_score + cw * colour_score) + 0.20 * verification)
            margin = discriminative_margin(patch, args)
            
            if margin >= args.negative_margin and score > best_score:
                best_score = score
                best_location = (x + left, y + top)
                best_size = (w, h)
                
            rx, ry = max(1, w // 3), max(1, h // 3)
            combined[max(0,y-ry):y+ry+1, max(0,x-rx):x+rx+1] = -1
            
    return best_score, best_location, best_size


def make_person_snapshot(clean_frame, person, frame_number, time_seconds):
    frame_h, frame_w = clean_frame.shape[:2]
    x1, y1, x2, y2 = person["box"]
    center_x, center_y = person["center"]
    track_id = person["track_id"]
    observed = person["badge_location"] is not None
    
    if observed:
        badge_x, badge_y = person["badge_location"]
        badge_w, badge_h = person["badge_size"]

    crop_x1 = max(0, x1 - SNAPSHOT_PADDING)
    crop_y1 = max(0, y1 - SNAPSHOT_PADDING)
    crop_x2 = min(frame_w, x2 + SNAPSHOT_PADDING)
    crop_y2 = min(frame_h, y2 + SNAPSHOT_PADDING)
    crop = clean_frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()

    scale = max(1.0, MIN_SNAPSHOT_WIDTH / crop.shape[1])
    
    if scale > 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)

    px1 = int((x1 - crop_x1) * scale)
    py1 = int((y1 - crop_y1) * scale)
    px2 = int((x2 - crop_x1) * scale)
    py2 = int((y2 - crop_y1) * scale)
    cv2.rectangle(crop, (px1, py1), (px2, py2), (0, 255, 0), 2)

    if observed:
        bx1 = int((x1 + badge_x - crop_x1) * scale)
        by1 = int((y1 + badge_y - crop_y1) * scale)
        bx2 = int((x1 + badge_x + badge_w - crop_x1) * scale)
        by2 = int((y1 + badge_y + badge_h - crop_y1) * scale)
        cv2.rectangle(crop, (bx1, by1), (bx2, by2), (0, 0, 255), 2)

    lines = [
        f"STAFF ID {track_id} | " + (f"Match: {person['score']:.2f}" if observed else "Tracked"),
        f"Frame {frame_number} | Time {time_seconds:.2f}s",
        f"Box: x1={x1} y1={y1} x2={x2} y2={y2}",
        f"Center: ({center_x}, {center_y})",
        f"Badge: x={x1 + badge_x} y={y1 + badge_y} w={badge_w} h={badge_h}" if observed else "Badge: not observed in this frame",
    ]
    
    line_height = 24
    
    banner = np.zeros((line_height * len(lines) + 12, crop.shape[1], 3),
                      dtype=np.uint8)
    
    for index, text in enumerate(lines):
        cv2.putText(
            banner,
            text,
            (8, 22 + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return np.vstack([crop, banner])


def make_full_frame_snapshot(clean_frame, person, frame_number, time_seconds):
    image = clean_frame.copy()
    x1, y1, x2, y2 = person["box"]
    observed = person["badge_location"] is not None
    
    if observed:
        badge_x, badge_y = person["badge_location"]
        badge_w, badge_h = person["badge_size"]

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    if observed:
        cv2.rectangle(image, (x1 + badge_x, y1 + badge_y),
                      (x1 + badge_x + badge_w, y1 + badge_y + badge_h),
                      (0, 0, 255), 2)

    label = (f"STAFF ID {person['track_id']} ({x1},{y1})-({x2},{y2}) " +
             (f"match {person['score']:.2f}" if observed else "tracked"))
    cv2.putText(image, label, (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(image, f"Frame {frame_number} | {time_seconds:.2f}s",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                cv2.LINE_AA)
    
    return image


def enough_evidence(hits, args):
    strong = sum(hit[2] >= args.strong_score for hit in hits)
    
    if strong >= args.hits:
        return True
    
    return (len(hits) >= max(args.hits, args.weak_hits)
            and hits[-1][0] - hits[0][0] >= WEAK_MIN_SPAN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(BASE_DIR / "sample.mp4"))
    parser.add_argument("--templates", "--template", nargs=2, default=[str(BASE_DIR / "positive_1.png"), str(BASE_DIR / "positive_0.png")], help="Black-shirt template first, white-shirt template second")
    parser.add_argument("--model", default="yolo26n-seg.pt")
    parser.add_argument("--confidence", type=float, default=.30)
    parser.add_argument("--badge-threshold", type=float, default=.67)
    parser.add_argument("--binary-threshold", type=float, default=.55)
    parser.add_argument("--min-contrast", type=float, default=10)
    parser.add_argument("--min-light", type=float, default=80)
    parser.add_argument("--mask-overlap", type=float, default=.92)
    parser.add_argument("--interval", type=int, default=3)
    parser.add_argument("--candidate-interval", type=int, default=1)
    parser.add_argument("--backfill", type=int, default=60)
    parser.add_argument("--hits", type=int, default=CONFIRM_HITS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--save-full-frame", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--hide-debug", action="store_true")
    parser.add_argument("--negative-margin", type=float, default=.08)
    parser.add_argument("--strong-score", type=float, default=STRONG_SCORE)
    parser.add_argument("--weak-hits", type=int, default=WEAK_HITS)
    parser.add_argument("--snapshot-seconds", type=float, default=0.3)
    parser.add_argument("--max-snapshots", type=int, default=20, help="0 means unlimited")
    args = parser.parse_args()
    
    if not np.isfinite(args.snapshot_seconds) or args.snapshot_seconds <= 0 or args.max_snapshots < 0:
        parser.error("Invalid snapshot settings")
        
    if not args.badge_threshold <= args.strong_score <= 1 or args.weak_hits < 2:
        parser.error("Invalid adaptive confirmation settings")
        
    with np.load(BASE_DIR / "badge_reference_patches.npz", allow_pickle=False) as refs:
        positives = [refs[k] for k in refs.files if k.startswith("positive_")]
        negatives = [refs[k] for k in refs.files if k.startswith("negative_")]
        
    args.positive_vectors = reference_vectors(positives)
    args.negative_vectors = reference_vectors(negatives)
    args.debug = not args.hide_debug
    
    if not 0 <= args.mask_overlap <= 1 or not 0 <= args.badge_threshold <= 1:
        parser.error("Overlap and score must be between 0 and 1")
        
    if args.candidate_interval < 1 or args.backfill < 0 or args.interval < 1 or args.hits < 1 or (args.hits-1)*args.interval >= CONFIRM_WINDOW:
        parser.error("Choose positive interval and hits that fit the confirmation window")
        
    bank = []
    
    for filename, profile in zip(args.templates, ("black", "white")):
        path = Path(filename)
        
        if not path.is_absolute():
            path = BASE_DIR / path
            
        if not path.is_file():
            raise FileNotFoundError(f"Missing template: {path}")
        
        data = np.frombuffer(path.read_bytes(), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        
        if image is None:
            raise ValueError(f"Unreadable template: {path}")
        
        variants = build_template_rotations(image, profile)
        
        if not variants:
            raise ValueError(f"No valid variants: {path}")
        
        bank.extend(variants)
        
        print(f"Loaded {path.name}: {len(variants)} variants ({profile})")
        
    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.video)
    
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(3)), int(cap.get(4))
    output = BASE_DIR / "staff_continuity_v5_flat_results"
    snapshots = output / "staff_snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    writer = None
    
    if args.save_video:
        writer = cv2.VideoWriter(str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height))
        
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Cannot open output video writer")
        
    states, best_scores, records = {}, {}, {}
    diagnostics = []
    snapshot_counts, last_snapshot = {}, {}
    snapshot_interval = max(1, round(fps * args.snapshot_seconds))
    number = 0
    
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            
            number += 1
            seconds = (number-1)/fps
            clean = frame.copy()
            kwargs = dict(persist=True, tracker="bytetrack.yaml", classes=[0], conf=args.confidence, retina_masks=True, verbose=False)
            
            if args.device is not None:
                kwargs["device"] = args.device
                
            result = model.track(clean, **kwargs)[0]
            count = 0
            
            if result.boxes is not None and result.boxes.id is not None and result.masks is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()
                masks = result.masks.data.cpu().numpy()
                
                for box, tid, mask in zip(boxes, ids, masks):
                    x1,y1,x2,y2 = map(int,box)
                    x1,y1,x2,y2 = max(0,x1),max(0,y1),min(width,x2),min(height,y2)
                    w,h = x2-x1,y2-y1
                    
                    if min(w,h)<8:
                        continue
                    
                    if mask.shape != (height,width):
                        mask = cv2.resize(mask,(width,height),interpolation=cv2.INTER_NEAREST)
                        
                    body = mask[y1:y2,x1:x2] > .5
                    state = states.setdefault(tid, dict(hits=deque(), last_check=-1000, last_seen=number, last_hit=-1000, score=0., confirmed=False, history=deque()))
                    
                    if number - state["last_seen"] > 8:
                        state["history"].clear()
                        state["hits"].clear()
                        state["confirmed"] = False
                        state["last_hit"] = -1000
                    state["last_seen"] = number
                    fresh = False
                    location = size = None
                    check_interval = args.candidate_interval if not state["confirmed"] and (state["hits"] or state["score"] >= args.badge_threshold - .03) else args.interval
                    
                    if number-state["last_check"] >= check_interval:
                        state["last_check"] = number
                        score,location,size = find_badge(clean[y1:y2,x1:x2],body,bank,args)
                        state["score"] = score
                        diagnostics.append([number, tid, score, int(location is not None), int(location is not None and score >= args.badge_threshold), float(body.mean())])
                        
                        if location is not None and score >= args.badge_threshold:
                            bx,by = location
                            bw,bh = size
                            pos = ((bx+bw/2)/w,(by+bh/2)/h)
                            hits = state["hits"]
                            
                            while hits and number-hits[0][0]>=CONFIRM_WINDOW:
                                hits.popleft()
                            
                            if hits and get_distance(pos,tuple(np.median([v[1] for v in hits],axis=0))) > POSITION_TOLERANCE:
                                hits.clear()
                            
                            if not hits or number - hits[-1][0] >= MIN_HIT_SPACING:
                                hits.append((number,pos,score))
                            state["last_hit"] = number
                            fresh = True
                            
                            if enough_evidence(hits, args):
                                state["confirmed"] = True
                    
                    if state["confirmed"] and number - state["last_hit"] >= STAFF_HOLD_FRAMES:
                        state["confirmed"] = False
                        state["hits"].clear()
                    
                    elif not state["confirmed"]:
                        
                        while state["hits"] and number - state["hits"][0][0] >= CONFIRM_WINDOW:
                            state["hits"].popleft()
                    
                    confirmed = state["confirmed"]
                    center = get_center((x1,y1,x2,y2))
                    row = [number,seconds,tid,*center,state["score"],int(fresh),x1+location[0] if fresh else "",y1+location[1] if fresh else "",size[0] if fresh else "",size[1] if fresh else ""]
                    history = state["history"]
                    history.append(row)
                    
                    while history and number-history[0][0] > args.backfill:
                        history.popleft()
                    
                    if confirmed:
                        for previous in history:
                            key = (previous[0], tid)
                            
                            if key not in records:
                                status = "observed" if previous[6] else "inferred_backfill" if previous[0] != number else "inferred_tracking"
                                records[key] = previous + [status]
                        history.clear()
                        
                    if confirmed:
                        count += 1
                        records[(number,tid)] = row + ["observed" if fresh else "inferred_tracking"]
                        best_scores[tid] = max(best_scores.get(tid, 0), state["score"])
                        saved = snapshot_counts.get(tid, 0)
                        
                        if (args.max_snapshots == 0 or saved < args.max_snapshots) and number - last_snapshot.get(tid, -1000000) >= snapshot_interval:
                            person = dict(box=(x1,y1,x2,y2), center=center, track_id=tid, score=state["score"], badge_location=location if fresh else None, badge_size=size if fresh else None)
                            stem = f"staff_ID{tid}_frame_{number:06d}"
                            
                            if cv2.imwrite(str(snapshots / f"{stem}.jpg"), make_person_snapshot(clean,person,number,seconds)):
                                snapshot_counts[tid] = saved + 1
                                last_snapshot[tid] = number
                                
                                if args.save_full_frame:
                                    cv2.imwrite(str(snapshots / f"{stem}_full.jpg"), make_full_frame_snapshot(clean,person,number,seconds))
                    
                    if confirmed or args.debug:
                        color = (0,255,0) if confirmed else (0,200,255)
                        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                        label = f"{'STAFF' if confirmed else 'Person'} {tid} | {state['score']:.2f} | Hits {len(state['hits'])} | Strong {sum(v[2] >= args.strong_score for v in state['hits'])}/{args.hits}"
                        cv2.putText(frame,label,(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
                        
                        if location is not None:
                            bx,by = location
                            bw,bh = size
                            cv2.rectangle(frame,(x1+bx,y1+by),(x1+bx+bw,y1+by+bh),(0,0,255) if fresh else (255,180,0),2)
                        
                        if confirmed:
                            cv2.circle(frame,center,4,(255,0,0),-1)
            
            for tid in list(states):
                if number-states[tid]["last_seen"]>90:
                    del states[tid]
            
            detected = len(result.boxes) if result.boxes is not None else 0
            tracked = len(result.boxes.id) if result.boxes is not None and result.boxes.id is not None else 0
            cv2.putText(frame,f"Frame {number} | People {detected} | Tracks {tracked} | Staff {count}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.imshow("FootfallCam - Segmentation Staff Tracking",frame)
            
            if writer is not None:
                writer.write(frame)
            
            if cv2.waitKey(1)&255==ord('q'):
                break
    
    finally:
        cap.release()
        
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        
        with (output/"staff_frames.csv").open("w",newline="") as f:
            out = csv.writer(f)
            out.writerow(["frame","time_seconds","track_id","center_x","center_y","last_score","badge_observed","badge_x","badge_y","badge_w","badge_h","record_type"])
            out.writerows(records[k] for k in sorted(records))
        
        with (output/"badge_diagnostics.csv").open("w",newline="") as f:
            out = csv.writer(f)
            out.writerow(["frame","track_id","best_score","candidate_found","passed_threshold","person_mask_fraction"])
            out.writerows(diagnostics)
        
        print(f"Processed {number} frames; {len(best_scores)} confirmed track IDs. Results: {output}")


if __name__ == "__main__":
    main()
