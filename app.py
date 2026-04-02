from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import streamlit as st


st.set_page_config(
    page_title="CV Interactive Lab",
    page_icon="CV",
    layout="wide",
)


def inject_style() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.2rem;
                padding-bottom: 1.5rem;
            }
            .stApp {
                background:
                    radial-gradient(circle at 10% -10%, rgba(0, 201, 255, 0.14), rgba(0, 0, 0, 0) 30%),
                    radial-gradient(circle at 95% 10%, rgba(255, 174, 0, 0.10), rgba(0, 0, 0, 0) 25%),
                    linear-gradient(160deg, #0b1020 0%, #10162c 45%, #0f1a1f 100%);
            }
            h1, h2, h3, h4 {
                letter-spacing: 0.3px;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #111934 0%, #0d1429 100%);
            }
            .cv-card {
                border: 1px solid rgba(120, 140, 180, 0.3);
                border-radius: 14px;
                padding: 0.8rem 1rem;
                background: rgba(20, 29, 52, 0.45);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def file_to_bgr(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image. Please upload a valid image file.")
    return img


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def sobel_gradient(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)
    return mag, angle


def non_maximum_suppression(magnitude: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
    h, w = magnitude.shape
    angle = np.rad2deg(angle_rad)
    angle[angle < 0] += 180.0
    nms = np.zeros((h, w), dtype=np.float32)

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            q = 0.0
            r = 0.0
            a = angle[y, x]

            if (0 <= a < 22.5) or (157.5 <= a <= 180):
                q = magnitude[y, x + 1]
                r = magnitude[y, x - 1]
            elif 22.5 <= a < 67.5:
                q = magnitude[y + 1, x - 1]
                r = magnitude[y - 1, x + 1]
            elif 67.5 <= a < 112.5:
                q = magnitude[y + 1, x]
                r = magnitude[y - 1, x]
            elif 112.5 <= a < 157.5:
                q = magnitude[y - 1, x - 1]
                r = magnitude[y + 1, x + 1]

            if magnitude[y, x] >= q and magnitude[y, x] >= r:
                nms[y, x] = magnitude[y, x]

    return nms


def hysteresis_threshold(img: np.ndarray, low: int, high: int) -> np.ndarray:
    strong = 255
    weak = 75

    out = np.zeros_like(img, dtype=np.uint8)
    strong_mask = img >= high
    weak_mask = (img >= low) & (img < high)
    out[strong_mask] = strong
    out[weak_mask] = weak

    kernel = np.ones((3, 3), dtype=np.uint8)
    while True:
        strong_prev = out == strong
        connected = cv2.dilate(strong_prev.astype(np.uint8), kernel, iterations=1) > 0
        promote = connected & (out == weak)
        if not np.any(promote):
            break
        out[promote] = strong

    out[out != strong] = 0
    return out


@st.cache_data(show_spinner=False)
def cached_canny_nms(file_bytes: bytes, low: int, high: int) -> tuple[np.ndarray, np.ndarray]:
    img = file_to_bgr(file_bytes)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)

    mag, angle = sobel_gradient(gray)
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    nms = non_maximum_suppression(mag, angle)
    nms_norm = cv2.normalize(nms, None, 0, 255, cv2.NORM_MINMAX)
    edges = hysteresis_threshold(nms_norm, low=low, high=high)
    return mag_norm, edges


@st.cache_data(show_spinner=False)
def cached_harris(
    file_bytes: bytes,
    block_size: int,
    ksize: int,
    k: float,
    response_threshold_ratio: float,
) -> tuple[np.ndarray, int]:
    img = file_to_bgr(file_bytes)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_f = np.float32(gray)

    dst = cv2.cornerHarris(gray_f, block_size, ksize, k)
    dst = cv2.dilate(dst, None)
    thresh = response_threshold_ratio * dst.max()

    ys, xs = np.where(dst > thresh)
    vis = img.copy()
    for x, y in zip(xs, ys):
        cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 255), -1)
    return vis, int(len(xs))


@st.cache_data(show_spinner=False)
def cached_sift_points(
    file_bytes: bytes,
    nfeatures: int,
    contrast_threshold: float,
    edge_threshold: float,
) -> tuple[np.ndarray, int]:
    img = file_to_bgr(file_bytes)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
    )
    kps, _ = sift.detectAndCompute(gray, None)
    vis = cv2.drawKeypoints(
        img,
        kps,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        color=(0, 255, 0),
    )
    return vis, len(kps)


def get_matcher(use_flann: bool) -> cv2.DescriptorMatcher:
    if use_flann:
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=80)
        return cv2.FlannBasedMatcher(index_params, search_params)
    return cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)


def ratio_test_knn(
    matcher: cv2.DescriptorMatcher,
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio: float,
) -> tuple[list[cv2.DMatch], int]:
    knn = matcher.knnMatch(desc1, desc2, k=2)
    good: list[cv2.DMatch] = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good, len(knn)


@st.cache_data(show_spinner=False)
def cached_matching_pipeline(
    file_a: bytes,
    file_b: bytes,
    nfeatures: int,
    ratio: float,
    ransac_thresh: float,
    use_flann: bool,
) -> dict[str, Any]:
    img_a = file_to_bgr(file_a)
    img_b = file_to_bgr(file_b)
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=nfeatures)
    kp_a, des_a = sift.detectAndCompute(gray_a, None)
    kp_b, des_b = sift.detectAndCompute(gray_b, None)

    keypoint_vis_a = cv2.drawKeypoints(
        img_a,
        kp_a,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        color=(0, 255, 0),
    )
    keypoint_vis_b = cv2.drawKeypoints(
        img_b,
        kp_b,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        color=(0, 255, 0),
    )

    result: dict[str, Any] = {
        "error": None,
        "keypoint_vis_a": keypoint_vis_a,
        "keypoint_vis_b": keypoint_vis_b,
        "initial_vis": None,
        "inlier_vis": None,
        "kp_a": len(kp_a),
        "kp_b": len(kp_b),
        "knn_pairs": 0,
        "good_matches": 0,
        "inliers": 0,
        "homography": None,
    }

    if des_a is None or des_b is None:
        result["error"] = "No valid descriptors in at least one image."
        return result

    matcher = get_matcher(use_flann=use_flann)
    good_matches, knn_pairs = ratio_test_knn(matcher, des_a, des_b, ratio)
    result["knn_pairs"] = knn_pairs
    result["good_matches"] = len(good_matches)

    result["initial_vis"] = cv2.drawMatches(
        img_a,
        kp_a,
        img_b,
        kp_b,
        good_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    if len(good_matches) < 4:
        result["error"] = "Fewer than 4 matches after ratio test."
        return result

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, ransac_thresh)
    if H is None or mask is None:
        result["error"] = "RANSAC failed to estimate a stable homography."
        return result

    inlier_mask = mask.ravel().astype(bool)
    inlier_matches = [m for m, keep in zip(good_matches, inlier_mask) if keep]
    result["inliers"] = len(inlier_matches)
    result["homography"] = H
    result["inlier_vis"] = cv2.drawMatches(
        img_a,
        kp_a,
        img_b,
        kp_b,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return result


def compute_canvas(
    images: list[np.ndarray],
    homographies_to_ref: list[np.ndarray],
) -> tuple[np.ndarray, int, int]:
    corners_all = []
    for img, H in zip(images, homographies_to_ref):
        h, w = img.shape[:2]
        corners = np.array(
            [[0, 0], [w, 0], [w, h], [0, h]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners, H)
        corners_all.append(warped.reshape(-1, 2))

    all_pts = np.concatenate(corners_all, axis=0)
    min_x, min_y = np.floor(all_pts.min(axis=0)).astype(np.int32)
    max_x, max_y = np.ceil(all_pts.max(axis=0)).astype(np.int32)

    tx = -min_x if min_x < 0 else 0
    ty = -min_y if min_y < 0 else 0
    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)

    canvas_w = int(max_x - min_x)
    canvas_h = int(max_y - min_y)
    canvas_w = max(canvas_w, 1)
    canvas_h = max(canvas_h, 1)
    return T, canvas_w, canvas_h


def crop_nonzero_region(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    coords = cv2.findNonZero((gray > 0).astype(np.uint8))
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    return img[y : y + h, x : x + w]


def compose_panorama(
    images: list[np.ndarray],
    homographies_to_ref: list[np.ndarray],
    mode: str,
) -> np.ndarray:
    T, canvas_w, canvas_h = compute_canvas(images, homographies_to_ref)

    if mode == "overlay":
        pano = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        for img, H in zip(images, homographies_to_ref):
            M = T @ H
            warped = cv2.warpPerspective(img, M, (canvas_w, canvas_h))
            mask = cv2.warpPerspective(
                np.ones(img.shape[:2], dtype=np.uint8),
                M,
                (canvas_w, canvas_h),
            )
            pano[mask > 0] = warped[mask > 0]
        return crop_nonzero_region(pano)

    acc = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    weight = np.zeros((canvas_h, canvas_w, 1), dtype=np.float32)
    for img, H in zip(images, homographies_to_ref):
        M = T @ H
        warped = cv2.warpPerspective(img, M, (canvas_w, canvas_h)).astype(np.float32)
        mask = cv2.warpPerspective(
            np.ones(img.shape[:2], dtype=np.float32),
            M,
            (canvas_w, canvas_h),
        )[..., None]
        acc += warped * mask
        weight += mask

    pano = (acc / np.clip(weight, 1e-6, None)).astype(np.uint8)
    return crop_nonzero_region(pano)


@st.cache_data(show_spinner=False)
def cached_panorama_pipeline(
    image_bytes_list: tuple[bytes, ...],
    nfeatures: int,
    ratio: float,
    ransac_thresh: float,
    min_matches: int,
    use_flann: bool,
) -> dict[str, Any]:
    if len(image_bytes_list) < 2:
        return {"error": "At least two images are required."}

    images = [file_to_bgr(b) for b in image_bytes_list]
    grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in images]
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    features = [sift.detectAndCompute(gray, None) for gray in grays]

    homographies: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
    pair_stats: list[dict[str, Any]] = []

    for i in range(1, len(images)):
        kp_prev, des_prev = features[i - 1]
        kp_cur, des_cur = features[i]

        if des_prev is None or des_cur is None:
            return {"error": f"Descriptors missing for image pair {i} and {i + 1}."}

        matcher = get_matcher(use_flann=use_flann)
        good_matches, knn_pairs = ratio_test_knn(matcher, des_cur, des_prev, ratio)

        if len(good_matches) < max(4, min_matches):
            return {
                "error": (
                    f"Not enough valid matches for pair {i} -> {i + 1} "
                    f"({len(good_matches)} found)."
                )
            }

        src = np.float32([kp_cur[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst = np.float32([kp_prev[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
        if H is None or mask is None:
            return {"error": f"RANSAC failed for pair {i} -> {i + 1}."}

        inlier_count = int(mask.sum())
        if inlier_count < 4:
            return {"error": f"Insufficient inliers for pair {i} -> {i + 1}: {inlier_count}."}

        homographies.append(homographies[-1] @ H)
        pair_stats.append(
            {
                "pair": f"{i} -> {i + 1}",
                "kp_prev": len(kp_prev),
                "kp_cur": len(kp_cur),
                "knn_pairs": knn_pairs,
                "ratio_pass": len(good_matches),
                "inliers": inlier_count,
            }
        )

    pano_overlay = compose_panorama(images, homographies, mode="overlay")
    pano_feather = compose_panorama(images, homographies, mode="feather")
    return {
        "error": None,
        "overlay": pano_overlay,
        "feather": pano_feather,
        "pair_stats": pair_stats,
    }


def canny_module() -> None:
    st.subheader("1) Canny Edge Detection and NMS Comparison")
    st.caption("Left: Sobel magnitude before NMS. Right: thin edge map after NMS and hysteresis.")

    uploaded = st.file_uploader(
        "Upload one image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        key="mod_canny_file",
    )
    c1, c2 = st.columns(2)
    with c1:
        low = st.slider("Low Threshold", 0, 255, 50, 1, key="mod_canny_low")
    with c2:
        high = st.slider("High Threshold", 0, 255, 150, 1, key="mod_canny_high")

    if high <= low:
        st.warning("High threshold must be larger than low threshold.")
        return

    if uploaded is None:
        st.info("Please upload an image first.")
        return

    with st.spinner("Computing Sobel, NMS, and hysteresis thresholding..."):
        mag, edges = cached_canny_nms(uploaded.getvalue(), low, high)

    left, right = st.columns(2)
    with left:
        st.image(mag, clamp=True, channels="GRAY", caption="Pre-NMS Sobel Gradient Magnitude")
    with right:
        st.image(edges, clamp=True, channels="GRAY", caption="Post-NMS Single-Pixel Edge Map")


def feature_module() -> None:
    st.subheader("2) Feature Detection Comparison (Harris vs SIFT)")

    uploaded = st.file_uploader(
        "Upload one image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        key="mod_feature_file",
    )
    method = st.selectbox("Method", ["Harris", "SIFT"], key="mod_feature_method")

    if uploaded is None:
        st.info("Please upload an image first.")
        return

    file_bytes = uploaded.getvalue()

    if method == "Harris":
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            block_size = st.slider("blockSize", 2, 8, 2, 1)
        with c2:
            ksize = st.select_slider("ksize", options=[3, 5, 7], value=3)
        with c3:
            k = st.slider("k", 0.02, 0.10, 0.04, 0.005)
        with c4:
            response_ratio = st.slider("Response Threshold Ratio", 0.001, 0.200, 0.010, 0.001)

        with st.spinner("Running Harris corner detection..."):
            vis, count = cached_harris(file_bytes, block_size, ksize, k, response_ratio)
        st.image(bgr_to_rgb(vis), caption=f"Harris Corners (red filled circles) | Count: {count}")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        nfeatures = st.slider("nfeatures", 100, 5000, 1200, 50)
    with c2:
        contrast_threshold = st.slider("contrastThreshold", 0.01, 0.10, 0.04, 0.005)
    with c3:
        edge_threshold = st.slider("edgeThreshold", 5.0, 30.0, 10.0, 0.5)

    with st.spinner("Extracting SIFT keypoints with rich visualization..."):
        vis, count = cached_sift_points(file_bytes, nfeatures, contrast_threshold, edge_threshold)
    st.image(
        bgr_to_rgb(vis),
        caption=f"SIFT Keypoints (DRAW_RICH_KEYPOINTS) | Count: {count}",
    )


def matching_module() -> None:
    st.subheader("3) Image Matching and RANSAC Pipeline Visualization")

    col_a, col_b = st.columns(2)
    with col_a:
        file_a = st.file_uploader(
            "Upload Image A",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            key="mod_match_a",
        )
    with col_b:
        file_b = st.file_uploader(
            "Upload Image B",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            key="mod_match_b",
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        nfeatures = st.slider("nfeatures", 200, 5000, 1500, 50, key="mod_match_nfeatures")
    with c2:
        ratio = st.slider("Lowe Ratio", 0.50, 0.95, 0.75, 0.01, key="mod_match_ratio")
    with c3:
        ransac_thresh = st.slider(
            "RANSAC Reproj Threshold",
            1.0,
            10.0,
            4.0,
            0.5,
            key="mod_match_ransac",
        )
    with c4:
        matcher_name = st.selectbox("Matcher", ["FLANN", "BFMatcher"], key="mod_match_matcher")

    if file_a is None or file_b is None:
        st.info("Please upload both images.")
        return

    with st.spinner("Running SIFT, KNN matching, ratio test, and RANSAC..."):
        result = cached_matching_pipeline(
            file_a.getvalue(),
            file_b.getvalue(),
            nfeatures=nfeatures,
            ratio=ratio,
            ransac_thresh=ransac_thresh,
            use_flann=(matcher_name == "FLANN"),
        )

    metric_cols = st.columns(5)
    metric_cols[0].metric("KP-A", result["kp_a"])
    metric_cols[1].metric("KP-B", result["kp_b"])
    metric_cols[2].metric("KNN Pairs", result["knn_pairs"])
    metric_cols[3].metric("Ratio Pass", result["good_matches"])
    metric_cols[4].metric("RANSAC Inliers", result["inliers"])

    tabs = st.tabs(["Step 1: Keypoints", "Step 2: Initial Matches", "Step 3: RANSAC Inliers"])
    with tabs[0]:
        lcol, rcol = st.columns(2)
        lcol.image(bgr_to_rgb(result["keypoint_vis_a"]), caption="Image A Keypoints")
        rcol.image(bgr_to_rgb(result["keypoint_vis_b"]), caption="Image B Keypoints")
    with tabs[1]:
        if result["initial_vis"] is not None:
            st.image(bgr_to_rgb(result["initial_vis"]), caption="Initial Matches (after Ratio Test)")
    with tabs[2]:
        if result["inlier_vis"] is not None:
            st.image(bgr_to_rgb(result["inlier_vis"]), caption="RANSAC Inlier Matches")
        else:
            st.warning("No valid inlier visualization under current parameters.")

    if result["error"]:
        st.error(result["error"])

    if result["homography"] is not None:
        st.caption("Estimated Homography Matrix")
        st.code(np.array2string(result["homography"], precision=4, suppress_small=True))


def panorama_module() -> None:
    st.subheader("4) Multi-Image Panorama and Blending Comparison")
    st.caption("Upload overlapping images of the same scene. Stitching is done in upload order.")

    files = st.file_uploader(
        "Upload multiple images (at least 2)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
        key="mod_pano_files",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        nfeatures = st.slider("nfeatures", 300, 6000, 2000, 100, key="mod_pano_nfeatures")
    with c2:
        ratio = st.slider("Lowe Ratio", 0.50, 0.95, 0.75, 0.01, key="mod_pano_ratio")
    with c3:
        ransac_thresh = st.slider(
            "RANSAC Reproj Threshold",
            1.0,
            10.0,
            4.0,
            0.5,
            key="mod_pano_ransac",
        )
    with c4:
        min_matches = st.slider("Minimum Matches", 4, 60, 10, 1, key="mod_pano_minmatches")

    matcher_name = st.selectbox("Matcher", ["FLANN", "BFMatcher"], key="mod_pano_matcher")

    if not files or len(files) < 2:
        st.info("Please upload at least two images.")
        return

    bytes_tuple = tuple(f.getvalue() for f in files)
    with st.spinner("Running multi-image SIFT matching, RANSAC, and panorama blending..."):
        result = cached_panorama_pipeline(
            bytes_tuple,
            nfeatures=nfeatures,
            ratio=ratio,
            ransac_thresh=ransac_thresh,
            min_matches=min_matches,
            use_flann=(matcher_name == "FLANN"),
        )

    if result.get("error"):
        st.error(result["error"])
        return

    if result.get("pair_stats"):
        st.markdown('<div class="cv-card">Adjacent Pair Matching Stats</div>', unsafe_allow_html=True)
        st.table(result["pair_stats"])

    left, right = st.columns(2)
    with left:
        st.image(
            bgr_to_rgb(result["overlay"]),
            caption="Direct Overlay / No Blending (seams visible)",
        )
    with right:
        st.image(
            bgr_to_rgb(result["feather"]),
            caption="Linear Blending / Feathering (smooth transition)",
        )


def main() -> None:
    inject_style()
    st.title("Advanced Interactive Image Processing and Multi-View Geometry Demo")
    st.markdown(
        """
        This app demonstrates a full CV workflow: edge detection, local features,
        geometric matching, and panorama stitching.
        Use the sidebar to switch modules. Heavy operations are cached for speed.
        """
    )

    with st.sidebar:
        st.header("Navigation")
        module = st.radio(
            "Select Module",
            [
                "Canny + NMS",
                "Harris vs SIFT",
                "Matching + RANSAC",
                "Panorama + Blending",
            ],
        )
        st.markdown("---")
        st.caption("Tip: rerun with new parameters and leverage cached computations.")

    if module == "Canny + NMS":
        canny_module()
    elif module == "Harris vs SIFT":
        feature_module()
    elif module == "Matching + RANSAC":
        matching_module()
    else:
        panorama_module()


if __name__ == "__main__":
    main()
