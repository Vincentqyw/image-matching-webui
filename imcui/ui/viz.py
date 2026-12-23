"""Fast visualization utilities for keypoints, matches, lines, and warped pairs."""

from pathlib import Path
import typing
from typing import Dict, List, Optional, Tuple, Union

import cv2
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

np.random.seed(1995)
color_map = np.arange(100)
np.random.shuffle(color_map)

_TITLE_MARGIN_INCHES = 0.25
_WSPACE = 0.005
_MIN_FIG_WIDTH = 14.0
_MAX_FIG_WIDTH = 16.0
_DISPLAY_MAX_SIDE = 1600
_CANVAS_MAX_WIDTH = 2000
_GAP_PX = 8
_TITLE_H = 34


def _figure_size_for_images(
    images: List[np.ndarray],
    dpi: int,
    ncols: int = 1,
    title_margin_inches: float = _TITLE_MARGIN_INCHES,
) -> Tuple[Tuple[float, float], float, List[float]]:
    """Compute figure size, axes ``top`` fraction, and width ratios."""
    ratios = [img.shape[1] / img.shape[0] for img in images]
    natural_w = max(img.shape[0] for img in images) / dpi * sum(ratios)
    fig_w = min(max(natural_w, _MIN_FIG_WIDTH), _MAX_FIG_WIDTH)
    axes_h = fig_w / sum(ratios)
    fig_h = axes_h + title_margin_inches
    return (fig_w, fig_h), axes_h / fig_h, ratios


def fit_for_display(img: np.ndarray, *arrays):
    """Downscale ``img`` (and coordinate arrays) when larger than ``_DISPLAY_MAX_SIDE``."""
    h, w = img.shape[:2]
    side = max(h, w)
    if side <= _DISPLAY_MAX_SIDE:
        return (img, *arrays)
    scale = _DISPLAY_MAX_SIDE / side
    img = cv2.resize(
        img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    return (img, *(None if a is None else a * scale for a in arrays))


def _ensure_rgb_u8(img: np.ndarray) -> np.ndarray:
    arr = img.squeeze()
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        scale = 255.0 if (arr.size and float(np.nanmax(arr)) <= 1.0) else 1.0
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _draw_outlined_text(
    canvas: np.ndarray,
    lines: List[str],
    x: int,
    y: int,
    font_scale: float = 0.65,
    color: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_step = round(26 * font_scale / 0.65)
    for idx, line in enumerate(lines):
        pos = (x, y + idx * line_step)
        cv2.putText(canvas, line, pos, font, font_scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, line, pos, font, font_scale, color, 1, cv2.LINE_AA)


def compose_pair_canvas(
    img0: np.ndarray,
    img1: np.ndarray,
    titles: Optional[List[str]] = None,
) -> Tuple[np.ndarray, float, float, int, int]:
    """Compose two RGB images side-by-side at matched height with optional title bar.

    Returns ``(canvas, scale0, scale1, x1_offset, y_offset)``.
    """
    im0 = _ensure_rgb_u8(img0)
    im1 = _ensure_rgb_u8(img1)
    h0, w0 = im0.shape[:2]
    h1, w1 = im1.shape[:2]

    # Normalize both images to a common height bounded by _CANVAS_MAX_WIDTH
    target_h = min(max(h0, h1), 900)
    total_w = round(w0 * (target_h / h0)) + round(w1 * (target_h / h1)) + _GAP_PX
    if total_w > _CANVAS_MAX_WIDTH:
        target_h = max(
            64, round(target_h * (_CANVAS_MAX_WIDTH - _GAP_PX) / (total_w - _GAP_PX))
        )

    s0 = target_h / h0
    s1 = target_h / h1
    nw0, nw1 = max(1, round(w0 * s0)), max(1, round(w1 * s1))
    r0 = (
        im0
        if (nw0 == w0 and target_h == h0)
        else cv2.resize(
            im0,
            (nw0, target_h),
            interpolation=cv2.INTER_AREA if s0 < 1 else cv2.INTER_LINEAR,
        )
    )
    r1 = (
        im1
        if (nw1 == w1 and target_h == h1)
        else cv2.resize(
            im1,
            (nw1, target_h),
            interpolation=cv2.INTER_AREA if s1 < 1 else cv2.INTER_LINEAR,
        )
    )

    y_off = _TITLE_H if titles else 0
    x1_off = nw0 + _GAP_PX
    canvas = np.full((target_h + y_off, nw0 + _GAP_PX + nw1, 3), 255, dtype=np.uint8)
    canvas[y_off : y_off + target_h, :nw0] = r0
    canvas[y_off : y_off + target_h, x1_off : x1_off + nw1] = r1

    if titles:
        font = cv2.FONT_HERSHEY_SIMPLEX
        for title, x_start, width in (
            (titles[0] if len(titles) > 0 else "", 0, nw0),
            (titles[1] if len(titles) > 1 else "", x1_off, nw1),
        ):
            if not title:
                continue
            (tw, th), _ = cv2.getTextSize(title, font, 0.58, 1)
            tx = max(x_start + 4, x_start + (width - tw) // 2)
            ty = (y_off + th) // 2
            cv2.putText(
                canvas, title, (tx, ty), font, 0.58, (25, 25, 25), 1, cv2.LINE_AA
            )

    return canvas, s0, s1, x1_off, y_off


def _stroked_text(ax, x, y, text, fontsize=12, color="w", lw=2, **kwargs):
    """Add text with a dark outline so it is readable on any background."""
    t = ax.text(
        x, y, text, fontsize=fontsize, color=color, transform=ax.transAxes, **kwargs
    )
    t.set_path_effects(
        [
            path_effects.Stroke(linewidth=lw, foreground="k"),
            path_effects.Normal(),
        ]
    )
    return t


def _add_figure_lines(fig, pts0, pts1, colors, linewidths):
    """Draw segments ``pts0``-``pts1`` (display coords) across the figure."""
    to_fig = fig.transFigure.inverted()
    fig.add_artist(
        LineCollection(
            np.stack([to_fig.transform(pts0), to_fig.transform(pts1)], axis=1),
            colors=colors,
            linewidths=linewidths,
            transform=fig.transFigure,
            zorder=1,
        )
    )


def plot_images(
    imgs: List[np.ndarray],
    titles: Optional[List[str]] = None,
    cmaps: Union[str, List[str]] = "gray",
    dpi: int = 150,
    size: Optional[int] = None,
    pad: float = 0.0,
) -> plt.Figure:
    """Plot a set of images horizontally with minimal whitespace (paper-style)."""
    n = len(imgs)
    if not isinstance(cmaps, list):
        cmaps = [cmaps] * n
    if isinstance(titles, str):
        titles = [titles]

    figsize, top, width_ratios = _figure_size_for_images(imgs, dpi, ncols=n)
    fig, ax = plt.subplots(
        1, n, figsize=figsize, dpi=dpi, gridspec_kw={"width_ratios": width_ratios}
    )

    if n == 1:
        ax = [ax]
    for i in range(n):
        ax[i].imshow(imgs[i], cmap=plt.get_cmap(cmaps[i]))
        ax[i].get_yaxis().set_ticks([])
        ax[i].get_xaxis().set_ticks([])
        ax[i].set_axis_off()
        ax[i].margins(0, 0)
        for spine in ax[i].spines.values():
            spine.set_visible(False)
        if titles:
            ax[i].set_title(titles[i], pad=2, fontsize=12)

    plt.subplots_adjust(
        left=0.005, right=0.995, bottom=0, top=top, wspace=_WSPACE, hspace=0
    )
    return fig


def plot_color_line_matches(
    lines: List[np.ndarray],
    correct_matches: Optional[np.ndarray] = None,
    lw: float = 2.0,
    indices: Tuple[int, int] = (0, 1),
) -> matplotlib.figure.Figure:
    """Plot line matches for existing images with multiple colors."""
    n_lines = lines[0].shape[0]
    colors = sns.color_palette("husl", n_colors=n_lines)
    np.random.shuffle(colors)
    alphas = np.ones(n_lines)
    if correct_matches is not None:
        alphas[~np.array(correct_matches)] = 0.2

    fig = plt.gcf()
    ax = typing.cast(List[matplotlib.axes.Axes], fig.axes)
    assert len(ax) > max(indices)
    axes = [ax[i] for i in indices]
    fig.canvas.draw()

    rgba = np.column_stack([np.asarray(colors), alphas])
    for a, l in zip(axes, lines):  # noqa: E741
        _add_figure_lines(
            fig,
            a.transData.transform(l[:, 0]),
            a.transData.transform(l[:, 1]),
            rgba,
            lw,
        )

    return fig


def make_matching_figure(
    img0: np.ndarray,
    img1: np.ndarray,
    mkpts0: np.ndarray,
    mkpts1: np.ndarray,
    color: np.ndarray,
    titles: Optional[List[str]] = None,
    kpts0: Optional[np.ndarray] = None,
    kpts1: Optional[np.ndarray] = None,
    text: List[str] = [],
    dpi: int = 75,
    path: Optional[Path] = None,
    pad: float = 0.0,
) -> Optional[plt.Figure]:
    """Draw image pair with matches (paper-style Matplotlib figure)."""
    img0, mkpts0, kpts0 = fit_for_display(img0, mkpts0, kpts0)
    img1, mkpts1, kpts1 = fit_for_display(img1, mkpts1, kpts1)
    figsize, top, width_ratios = _figure_size_for_images([img0, img1], dpi, ncols=2)

    fig, axes = plt.subplots(
        1, 2, figsize=figsize, dpi=dpi, gridspec_kw={"width_ratios": width_ratios}
    )
    axes[0].imshow(img0)
    axes[1].imshow(img1)
    for i in range(2):
        axes[i].get_yaxis().set_ticks([])
        axes[i].get_xaxis().set_ticks([])
        axes[i].set_axis_off()
        axes[i].margins(0, 0)
        for spine in axes[i].spines.values():
            spine.set_visible(False)
        if titles is not None:
            axes[i].set_title(titles[i], pad=2, fontsize=12)

    plt.subplots_adjust(
        left=0.005, right=0.995, bottom=0, top=top, wspace=_WSPACE, hspace=0
    )

    if kpts0 is not None:
        assert kpts1 is not None
        axes[0].scatter(kpts0[:, 0], kpts0[:, 1], c="w", s=4, edgecolors="none")
        axes[1].scatter(kpts1[:, 0], kpts1[:, 1], c="w", s=4, edgecolors="none")

    if mkpts0.shape[0] != 0 and mkpts1.shape[0] != 0 and mkpts0.shape == mkpts1.shape:
        fig.canvas.draw()
        _add_figure_lines(
            fig,
            axes[0].transData.transform(mkpts0),
            axes[1].transData.transform(mkpts1),
            color,
            1.5,
        )
        axes[0].autoscale(enable=False)
        axes[1].autoscale(enable=False)
        axes[0].scatter(
            mkpts0[:, 0], mkpts0[:, 1], c=color[..., :3], s=5, edgecolors="none"
        )
        axes[1].scatter(
            mkpts1[:, 0], mkpts1[:, 1], c=color[..., :3], s=5, edgecolors="none"
        )

    if text:
        _stroked_text(
            axes[0], 0.01, 0.99, "\n".join(text), fontsize=12, va="top", ha="left"
        )

    if path:
        plt.savefig(str(path), bbox_inches="tight", pad_inches=0)
        plt.close()
        return None
    return fig


def error_colormap(err: np.ndarray, thr: float, alpha: float = 1.0) -> np.ndarray:
    """Create an RGBA colormap based on error values."""
    assert 0 < alpha <= 1.0, f"Invalid alpha value: {alpha}"
    x = 1 - np.clip(err / (thr * 2), 0, 1)
    return np.clip(
        np.stack([2 - x * 2, x * 2, np.zeros_like(x), np.ones_like(x) * alpha], -1),
        0,
        1,
    )


def fig2im(fig: matplotlib.figure.Figure) -> np.ndarray:
    """Convert a matplotlib figure directly to an RGB ``uint8`` array without PNG round-trip."""
    canvas = (
        fig.canvas if isinstance(fig.canvas, FigureCanvasAgg) else FigureCanvasAgg(fig)
    )
    canvas.draw()
    rgb = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return rgb


def draw_matches_core(
    mkpts0: np.ndarray,
    mkpts1: np.ndarray,
    img0: np.ndarray,
    img1: np.ndarray,
    conf: np.ndarray,
    titles: Optional[List[str]] = None,
    texts: Optional[List[str]] = None,
    dpi: int = 150,
    path: Optional[Path] = None,
    pad: float = 0.0,
) -> Optional[np.ndarray]:
    """Render matched keypoints and semi-transparent match lines via fast OpenCV compositing."""
    thr = 0.5
    conf_1d = np.nan_to_num(np.asarray(conf, dtype=np.float32).reshape(-1), nan=0.0)
    color = error_colormap(1 - conf_1d, thr, alpha=0.1)
    text = list(texts) if texts else [f"#Matches: {len(mkpts0)}"]

    if path:
        make_matching_figure(
            img0,
            img1,
            mkpts0,
            mkpts1,
            color,
            titles=titles,
            text=text,
            path=path,
            dpi=dpi,
        )
        return None

    canvas, s0, s1, x1_off, y_off = compose_pair_canvas(img0, img1, titles=titles)
    mk0 = np.asarray(mkpts0)
    mk1 = np.asarray(mkpts1)

    if mk0.size and mk1.size:
        mk0 = mk0.reshape(-1, 2)
        mk1 = mk1.reshape(-1, 2)
        if mk0.shape == mk1.shape:
            pts0 = np.rint(mk0 * s0).astype(np.int32)
            pts0[:, 1] += y_off
            pts1 = np.rint(mk1 * s1).astype(np.int32)
            pts1[:, 0] += x1_off
            pts1[:, 1] += y_off
            rgb_colors = np.clip(color[:, :3] * 255.0, 0, 255).astype(np.uint8)
            if len(rgb_colors) != len(pts0):
                rgb_colors = np.broadcast_to(
                    rgb_colors[:1]
                    if len(rgb_colors)
                    else np.array([[0, 235, 90]], dtype=np.uint8),
                    (len(pts0), 3),
                )

            # Draw match lines on an overlay and alpha-blend cleanly (keeps image details visible)
            overlay = canvas.copy()
            for (x0, y0), (x1, y1), col in zip(pts0, pts1, rgb_colors):
                c = (int(col[0]), int(col[1]), int(col[2]))
                cv2.line(
                    overlay, (int(x0), int(y0)), (int(x1), int(y1)), c, 1, cv2.LINE_AA
                )
            cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, dst=canvas)

            # Draw crisp keypoint dots on top
            for (x0, y0), (x1, y1), col in zip(pts0, pts1, rgb_colors):
                c = (int(col[0]), int(col[1]), int(col[2]))
                cv2.circle(canvas, (int(x0), int(y0)), 2, c, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(x1), int(y1)), 2, c, -1, cv2.LINE_AA)

    if text:
        _draw_outlined_text(canvas, text, 14, y_off + 28)
    return canvas


def draw_image_pairs(
    img0: np.ndarray,
    img1: np.ndarray,
    text: List[str] = [],
    dpi: int = 75,
    path: Optional[Path] = None,
    pad: float = 0.0,
) -> Optional[np.ndarray]:
    """Draw image pair horizontally with minimal whitespace."""
    canvas, _, _, _, y_off = compose_pair_canvas(img0, img1, titles=None)
    if text:
        _draw_outlined_text(canvas, list(text), 14, y_off + 28)
    if path:
        cv2.imwrite(str(path), canvas[:, :, ::-1])
        return None
    return canvas


def display_keypoints(pred: dict, titles: List[str] = []) -> np.ndarray:
    """Render detected keypoints on both images via fast OpenCV compositing."""
    canvas, s0, s1, x1_off, y_off = compose_pair_canvas(
        pred["image0_orig"], pred["image1_orig"], titles=titles or None
    )
    kpts0 = pred.get("keypoints0_orig")
    kpts1 = pred.get("keypoints1_orig")
    if kpts0 is not None and kpts1 is not None:
        k0 = np.asarray(kpts0)
        k1 = np.asarray(kpts1)
        p0 = (
            np.rint(k0.reshape(-1, 2) * s0).astype(np.int32)
            if k0.size
            else np.empty((0, 2), dtype=np.int32)
        )
        p1 = (
            np.rint(k1.reshape(-1, 2) * s1).astype(np.int32)
            if k1.size
            else np.empty((0, 2), dtype=np.int32)
        )
        dot_color = (0, 235, 90)
        for x, y in p0:
            cv2.circle(canvas, (int(x), int(y) + y_off), 2, dot_color, -1, cv2.LINE_AA)
        for x, y in p1:
            cv2.circle(
                canvas, (int(x) + x1_off, int(y) + y_off), 2, dot_color, -1, cv2.LINE_AA
            )
        _draw_outlined_text(
            canvas,
            [f"# keypoints0: {len(p0)}", f"# keypoints1: {len(p1)}"],
            14,
            y_off + 28,
        )
    return canvas


def display_matches(
    pred: Dict[str, np.ndarray],
    titles: List[str] = [],
    texts: List[str] = [],
    dpi: int = 150,
    tag: str = "KPTS_RAW",
) -> Tuple[np.ndarray, int]:
    """Display raw or RANSAC matches (keypoints or lines) between two images."""
    img0 = pred["image0_orig"]
    img1 = pred["image1_orig"]
    num_inliers = 0
    if tag == "KPTS_RAW":
        k0_key, k1_key, conf_key = "mkeypoints0_orig", "mkeypoints1_orig", "mconf"
    elif tag == "KPTS_RANSAC":
        k0_key, k1_key, conf_key = "mmkeypoints0_orig", "mmkeypoints1_orig", "mmconf"
    else:
        raise ValueError(f"Unknown tag: {tag}")

    confid = pred.get(conf_key)
    if (
        k0_key in pred
        and k1_key in pred
        and pred[k0_key] is not None
        and pred[k1_key] is not None
    ):
        mkpts0, mkpts1 = pred[k0_key], pred[k1_key]
        num_inliers = len(mkpts0)
        if confid is None:
            confid = np.ones(num_inliers)
        fig = draw_matches_core(
            mkpts0, mkpts1, img0, img1, confid, dpi=dpi, titles=titles, texts=texts
        )
    elif (
        "line0_orig" in pred
        and "line1_orig" in pred
        and pred["line0_orig"] is not None
        and pred["line1_orig"] is not None
    ):
        img0, mtlines0, mkpts0 = fit_for_display(
            img0, pred["line0_orig"], pred.get("line_keypoints0_orig")
        )
        img1, mtlines1, mkpts1 = fit_for_display(
            img1, pred["line1_orig"], pred.get("line_keypoints1_orig")
        )
        num_inliers = len(mtlines0)
        plot_images(
            [img0.squeeze(), img1.squeeze()],
            ["Image 0 - matched lines", "Image 1 - matched lines"],
        )
        fig = fig2im(plot_color_line_matches([mtlines0, mtlines1], lw=2))

        if mkpts0 is not None and mkpts1 is not None:
            num_inliers = len(mkpts0)
            mconf = pred.get("mconf", np.ones(num_inliers))
            fig_mkpts = draw_matches_core(mkpts0, mkpts1, img0, img1, mconf, dpi=dpi)
            h, w = fig_mkpts.shape[:2]
            fig = np.concatenate([fig_mkpts, cv2.resize(fig, (w, h))], axis=0)
    else:
        fig, _, _, _, _ = compose_pair_canvas(img0, img1, titles=titles or None)
    return fig, num_inliers
