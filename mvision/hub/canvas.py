import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision.transforms.functional import to_tensor


def im2tensor(image: np.ndarray, to_rgb=True):
    # assert np.issubdtype(image, np.integer)  # 0~255 BGR int -> 0~1 RGB float
    if to_rgb:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return to_tensor(image)


def tensor2im(x: torch.Tensor):
    assert isinstance(x, torch.Tensor)
    if len(x.shape) == 4:
        assert x.shape[0] == 1
        x = x.squeeze(0)
    assert len(x.shape) == 3  # 0~1 RGB float -> 0~255 BGR int
    np_img = (x * 255).int().numpy().astype(np.uint8)
    np_img = np_img[::-1].transpose((1, 2, 0))  # CHW to HWC, RGB to BGR, 0~1 to 0~255
    np_img = np.ascontiguousarray(np_img)
    return np_img


class Canvas:
    class CanvasLayer:
        def __init__(self, data, alpha):
            self.data = data
            self.alpha = alpha

    def __init__(self, image=None, backend="cv2") -> None:
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.3
        self.font_thickness = 1
        self.backend = backend
        self.color_presets = {}
        self.base_layer = None
        self.layers_by_order = []
        self.layers_by_alpha = {}
        if image is not None:
            self.load(image)

    def check_cv2(self, image):
        if isinstance(image, torch.Tensor):
            image = tensor2im(image)
        else:
            image = image.copy()
        assert isinstance(image, np.ndarray)
        return image

    def safe_pt(self, pt):
        # forced int point coords for cv2 functions
        return [int(x) for x in pt]

    def load(self, image):
        self.base_layer = self.import_image(image)

    def import_image(self, image):
        # Check & apply image colormap
        image = self.check_cv2(image)
        layer = self.CanvasLayer(image, 1)
        return layer

    def new_layer(self, alpha=1.0):
        if alpha in self.layers_by_alpha:
            return self.layers_by_alpha[alpha]
        assert self.base_layer is not None
        data = np.zeros_like(self.base_layer.data)
        layer = self.CanvasLayer(data, alpha)
        self.layers_by_order.append(layer)
        self.layers_by_alpha[alpha] = layer
        return layer

    def merge_layers(self):
        if len(self.layers_by_order) > 0 and self.base_layer is not None:
            base = self.base_layer.data
            for layer in self.layers_by_order:
                layer: Canvas.CanvasLayer
                valid = np.any(layer.data > 0, axis=2, keepdims=True).astype(base.dtype)
                invalid = 1 - valid
                alpha = layer.alpha
                current = layer.data
                if alpha >= 1:
                    base = base * invalid + current * valid
                elif alpha > 0:
                    # masked = cv2.addWeighted(base * foreground, 1 - alpha, layer * foreground, alpha, 0)
                    base = base * invalid + base * valid * (1 - alpha) + current * valid * alpha

            self.base_layer.data = base.clip(0, 255).astype(np.uint8)
            self.layers_by_order.clear()
            self.layers_by_alpha.clear()

    def color(self, id, light_theme=True):
        # get color from color queue, select random color if not found
        if id not in self.color_presets:
            if light_theme:
                color = list(np.random.random(size=3) * 128 + 128)  # light color
            else:
                color = list(np.random.random(size=3) * 128)  # dark color
            self.color_presets[id] = color
        return self.color_presets[id]

    def draw_point(self, pt1, thickness=3, radius=1, alpha=1.0, color=None):
        # draw a single point on canvas
        layer = self.new_layer(alpha)
        cv2.circle(
            img=layer.data,
            center=self.safe_pt(pt1),
            radius=radius,
            color=color if color else self.color(None),
            thickness=thickness,
        )

    def draw_line(self, pt1, pt2, thickness=3, alpha=1.0, color=None, lineType=cv2.LINE_AA):
        # draw a line on canvas
        layer = self.new_layer(alpha)
        cv2.line(
            img=layer.data,
            pt1=self.safe_pt(pt1),
            pt2=self.safe_pt(pt2),
            color=color if color else self.color(None),
            thickness=thickness,
            lineType=lineType,
        )

    def draw_text(self, text, pt1, alpha=1.0, color=(1, 1, 1), font_color=(255, 255, 255), font_scale=0.4):
        # draw labels with auto-fitting background color
        # draw background
        text_size, _ = cv2.getTextSize(text, self.font, font_scale, self.font_thickness)
        text_w, text_h = text_size
        if "\n" in text:
            for line in reversed(text.strip().split("\n")):
                self.draw_text(line, pt1, alpha, color, font_color, font_scale)
                x1, y1 = pt1
                pt1 = (x1, y1 + text_h + 2)
        else:
            layer = self.new_layer(alpha)
            x1, y1 = self.safe_pt(pt1)
            cv2.rectangle(
                img=layer.data,
                pt1=(x1, y1),
                pt2=(x1 + text_w + 2, y1 + text_h + 2),
                color=color,
                thickness=-1,
            )
            # draw texts
            cv2.putText(
                img=layer.data,
                text=text,
                org=(x1, y1 + text_h),
                fontFace=self.font,
                fontScale=font_scale,
                color=font_color,
                thickness=self.font_thickness,
            )

    def draw_box(self, pt1, pt2, alpha=1.0, thickness=1, color=None, title=None):
        # draw a bounding box / box with title on canvas
        layer = self.new_layer(alpha)
        color = color or self.color(title)
        cv2.rectangle(
            img=layer.data,
            pt1=self.safe_pt(pt1),
            pt2=self.safe_pt(pt2),
            color=color,
            thickness=thickness,
            lineType=4,
        )
        # draw labels with auto-fitting background color
        if title:
            text_size, _ = cv2.getTextSize(title, self.font, self.font_scale, self.font_thickness)
            _, text_h = text_size
            x1, y1 = self.safe_pt(pt1)
            self.draw_text(
                title,
                pt1=(x1, y1 - text_h - 2),
                font_scale=self.font_scale,
                font_color=color,
            )

    def draw_heatmap(self, feature, alpha=0.5):
        if self.base_layer is None:
            return
        h, w, _ = self.base_layer.data.shape
        assert len(feature.shape) == 2
        feature = np.array(feature.abs())
        # 处理边界情况，避免除零错误
        feature_min = feature.min()
        feature_max = feature.max()
        if feature_max > feature_min:
            heatmap = ((feature - feature_min) / (feature_max - feature_min) * 255).astype(np.uint8)
        else:
            heatmap = np.zeros_like(feature, dtype=np.uint8)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap = cv2.resize(heatmap, (w, h))
        layer = self.new_layer(alpha)
        layer.data += heatmap

    def draw_grid(self, grid_size=10):
        if self.base_layer is None:
            return
        h, w, _ = self.base_layer.data.shape
        assert h % grid_size == 0 and w % grid_size == 0
        for i in range(1, h // grid_size):
            self.draw_line((0, i * grid_size), (w - 1, i * grid_size), thickness=1, color=(1, 1, 1))
        for i in range(1, w // grid_size):
            self.draw_line((i * grid_size, 0), (i * grid_size, h - 1), thickness=1, color=(1, 1, 1))

    def darker(self, alpha=0.21):
        if self.base_layer is None:
            return
        h, w, _ = self.base_layer.data.shape
        self.draw_box(
            (0, 0),
            (w - 1, h - 1),
            alpha=alpha,
            thickness=-1,
            color=(1, 1, 1),
        )

    def image(self, target_size=None):
        self.merge_layers()
        if self.base_layer is None:
            return None
        if target_size is not None:
            # target_size: (width, height) for cv2.resize
            return cv2.resize(self.base_layer.data, target_size)
        return self.base_layer.data

    def save(self, filename):
        img = self.image()
        if img is not None:
            cv2.imwrite(filename, img)
        return self

    def show(self, title="test", wait_key=1, set_at_top=True, target_size=None):
        img = self.image(target_size=target_size)
        if img is None:
            return self

        if self.backend == "cv2":
            cv2.imshow(title, img)
            if set_at_top:
                cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
            cv2.waitKey(wait_key)
        elif self.backend == "plt":
            plt.imshow(img[:, :, ::-1], aspect="auto")
            plt.axis("off")
            plt.show()
        else:
            raise NotImplementedError
        return self

