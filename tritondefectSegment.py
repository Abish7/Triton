import cv2
import numpy as np
import os
from typing import Dict, List, Tuple, Optional
import time
import tritonclient.grpc as grpcclient
from tritonclient.grpc import InferInput, InferRequestedOutput
import json

def preprocessing(ima):
    imageList = []
    height, width = ima.shape[:2]
    widthOfEachImage = width
    imgcount = (int)(height / widthOfEachImage)
    leftover = height - (widthOfEachImage * imgcount)
    for i in range(imgcount):
        starty = i * widthOfEachImage
        startx = 0
        endx = startx + widthOfEachImage
        endy = starty + widthOfEachImage
        croppedImage = ima[starty : endy, startx : endx]
        imageList.append(croppedImage)
    if leftover > 0:
        starty = imgcount * widthOfEachImage
        startx = 0
        endx = startx + widthOfEachImage
        endy = starty + leftover
        lastCrop = ima[starty : endy, startx : endx]
        imageList.append(lastCrop)
    return imageList

def letterbox(im: np.ndarray,
              new_shape: Tuple[int, int],
              color=(114, 114, 114),
              auto_: bool = False,
              scaleFill: bool = False,
              scaleup: bool = True,
              stride: int = 32) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    shape = im.shape[:2]
    h0, w0 = shape
    new_w, new_h = new_shape
    r = min(new_w / w0, new_h / h0)
    if not scaleup:
        r = min(r, 1.0)

    dw = new_w - w0 * r 
    dh = new_h - h0 * r 

    if auto_:
        dw = np.mod(dw, stride)
        dh = np.mod(dh, stride)

    if scaleFill:
        dw, dh = 0.0, 0.0
        r_w = new_w / w0
        r_h = new_h / h0
        im_resized = cv2.resize(im, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return im_resized, (r_w, r_h), (0.0, 0.0)

    new_unpad_w = int(round(w0 * r))
    new_unpad_h = int(round(h0 * r))
    im_resized = cv2.resize(im, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

    dw /= 2
    dh /= 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    correction = (left + right + new_unpad_w) - new_shape[0]
    right = right-correction
    correc = (top + bottom + new_unpad_h) - new_shape[0]
    bottom = bottom - correc
    im_out = cv2.copyMakeBorder(im_resized, top,
                                 bottom, left, right, 
                                 cv2.BORDER_CONSTANT, value=color)
    return im_out, (r, r), (left, top)

def vector_product(shape: List[int]) -> int:
    p = 1
    for v in shape:
        p *= int(v)
    return p


def clip_boxes(box: np.ndarray, shape_wh: Tuple[int, int]) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    W, H = float(shape_wh[0]), float(shape_wh[1])
    x = np.clip(x, 0.0, W)
    y = np.clip(y, 0.0, H)
    w = np.clip(w, 0.0, W - x)
    h = np.clip(h, 0.0, H - y)
    return np.array([x, y, w, h], dtype=np.float32)


def scale_boxes(from_size: Tuple[int, int],
                box_xywh: np.ndarray,
                to_size: Tuple[int, int]) -> np.ndarray:
    fx, fy = to_size[0] / float(from_size[0]), to_size[1] / float(from_size[1])
    x, y, w, h = box_xywh.astype(np.float32)
    return np.array([x * fx, y * fy, w * fx, h * fy], dtype=np.float32)

def fill_blob(pre_img: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """
    Convert HWC BGR uint8 -> NCHW float32 (normalized 0..1)
    Returns (blob, shape)
    """
    img = pre_img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, 0).copy()
    shape = [img.shape[0], img.shape[1], img.shape[2], img.shape[3]]
    return img, shape


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def scale_image2(resized_mask: np.ndarray,
                 im0_shape: Tuple[int, int],
                 ratio_pad: Tuple[float, Tuple[float, float]]) -> np.ndarray:
    """
    Port of your C++ scale_image2:
    - resized_mask: mask in the letterboxed space (size==img1_shape)
    - im0_shape: original image (H, W)
    - ratio_pad: (gain, (pad_x, pad_y)) OR gain<0 to recompute
    Returns scaled to im0_shape (H,W)
    """
    im1_h, im1_w = resized_mask.shape[:2]
    im0_h, im0_w = im0_shape

    gain, (pad_x, pad_y) = ratio_pad

    if gain < 0.0:
        gain = min(im1_h / im0_h, im1_w / im0_w)
        pad_x = (im1_w - im0_w * gain) / 2.0
        pad_y = (im1_h - im0_h * gain) / 2.0

    left = int(pad_x)
    top = int(pad_y)
    right = int(im1_w - pad_x)
    bottom = int(im1_h - pad_y)

    left = max(0, min(left, im1_w - 1))
    top = max(0, min(top, im1_h - 1))
    right = max(left + 1, min(right, im1_w))
    bottom = max(top + 1, min(bottom, im1_h))

    clipped = resized_mask[top:bottom, left:right]
    scaled = cv2.resize(clipped, (im0_w, im0_h), interpolation=cv2.INTER_LINEAR)
    return scaled

class AutoBackendOnnx:
    def __init__(self,
                 task: str = "SEGMENT",
                 input_size: Tuple[int, int] = (640, 640),
                 stride: int = 32,
                 class_names: Optional[Dict[int, str]] = None
        ):

        self.task_ = task
        self.width = int(input_size[0])
        self.height = int(input_size[1])
        self.stride = int(stride)
        self.names = class_names or {}

        self.class_count_guess = max(self.names.keys(), default=-1) + 1 if self.names else None
    def getWidth(self) -> int:
        return self.width

    def getHeight(self) -> int:
        return self.height

    def getStride(self) -> int:
        return self.stride

    def getNames(self) -> Dict[int, str]:
        return self.names

    def forward(self,triton_client, input_tensors: np.ndarray) -> List[np.ndarray]:
        model_name = "model7"
        input_name = "images"
        output_name = "output0"
        output_name1 = "output1"
        input_data = input_tensors
        inputs = []
        inputs.append(InferInput(input_name, input_data.shape, "FP32"))
        inputs[0].set_data_from_numpy(input_data)
        outputs = []
        outputs.append(InferRequestedOutput(output_name))
        outputs.append(InferRequestedOutput(output_name1))
        response = triton_client.infer(model_name=model_name, inputs=inputs, outputs=outputs)
        return response, output_name, output_name1

    def predict_once(self, triton_client,
                     image: np.ndarray,
                     conf: float,
                     iou: float,
                     mask_threshold: float,
                     conversion_code: int = -1,
                     verbose: bool = False):

        preprocess_time = []
        inference_time = []
        postprocess_time = []

        img = image.copy()
        if conversion_code >= 0:
            img = cv2.cvtColor(img, conversion_code)

        new_shape = (self.getWidth(), self.getHeight())
        scaleFill = False
        auto_ = False
        pre_img, (gain_w, gain_h), (pad_w, pad_h) = letterbox(
            img, new_shape, color=(114, 114, 114),
            auto_=auto_, scaleFill=scaleFill, scaleup=True, stride=self.getStride()
        )
        cv2.imwrite('mask/preimage.png', pre_img)
        blob, input_shape = fill_blob(pre_img)
        response, output_name, output_name1 = self.forward(triton_client, blob)
        output_data = response.as_numpy(output_name)
        output1 = response.as_numpy(output_name1)
        output0 = output_data
        out0 = output0
        out1 = output1
        results = []
        names = self.getNames()
        class_names_num = len(names) if names else (self.class_count_guess or 80)

        if self.task_ == "SEGMENT":
            if out0.ndim == 3:
                out0 = np.transpose(out0, (0, 2, 1))
                out0 = out0[0]
            else:
                raise RuntimeError("Unexpected output[0] shape")
            
            iw = self.getWidth()
            ih = self.getHeight()
            mask_features_num = out1.shape[1]
            mh = out1.shape[2]
            mw = out1.shape[3]

            image_info = {"raw_size": (img.shape[1], img.shape[0])}

            seg_results = self.postprocess_masks(out0, out1, image_info,
                                                 class_names_num, conf, iou,
                                                 iw, ih, mw, mh, mask_features_num,
                                                 mask_threshold,
                                                 ratio_pad=(gain_w, (pad_w, pad_h)))
            results.extend(seg_results)
        else:
            raise RuntimeError(f"NotImplementedError: task: {self.task_}")


        if verbose:
            pre_t = preprocess_time[0] * 1000.0 if preprocess_time else 0.0
            inf_t = inference_time[0] * 1000.0 if inference_time else 0.0
            post_t = postprocess_time[0] * 1000.0 if postprocess_time else 0.0
            # print(f"image: {pre_img.shape[0]}x{pre_img.shape[1]} {len(results)} objs, "
            #       f"{pre_t + inf_t + post_t:.1f}ms")
            # print(f"Speed: {pre_t:.1f}ms preprocess, {inf_t:.1f}ms inference, "
            #       f"{post_t:.1f}ms postprocess per image "
            #       f"at shape (1, {pre_img.shape[2]}, {pre_img.shape[0]}, {pre_img.shape[1]})")

        return seg_results

    def postprocess_masks(self,
                          output0: np.ndarray,
                          output1: np.ndarray,
                          image_info: dict,
                          class_names_num: int,
                          conf_threshold: float,
                          iou_threshold: float,
                          iw: int, ih: int, mw: int, mh: int,
                          masks_features_num: int,
                          mask_threshold: float = 0.5,
                          ratio_pad: Tuple[float, Tuple[float, float]] = (-1.0, (0.0, 0.0))
                          ):

        results = []
        W0, H0 = image_info["raw_size"]

        data_width = class_names_num + 4 + masks_features_num
        rows = output0.shape[0]  
        class_ids = []
        confidences = []
        boxes = []
        masks = []

        pdata = output0.astype(np.float32)

        for r in range(rows):
            row = pdata[r]
            scores = row[4:4 + class_names_num]
            class_id = int(np.argmax(scores))
            max_conf = float(scores[class_id])

            if max_conf > conf_threshold:
                coeffs = row[4 + class_names_num:4 + class_names_num + masks_features_num]
                masks.append(coeffs.copy())

                out_w = row[2]
                out_h = row[3]
                out_left = max(row[0] - 0.5 * out_w + 0.5, 0.0)
                out_top = max(row[1] - 0.5 * out_h + 0.5, 0.0)
                bbox = np.array([out_left, out_top, out_w + 0.5, out_h + 0.5], dtype=np.float32)
                boxes.append(bbox)
                class_ids.append(class_id)
                confidences.append(max_conf)

        if not boxes:
            mask = np.zeros((H0, W0), dtype = np.uint8)
            return mask
        boxes_cv = [list(map(float, b)) for b in boxes]
        indices = cv2.dnn.NMSBoxes(boxes_cv, confidences, conf_threshold, iou_threshold)
        proto_full = output1[0]
        proto = proto_full.reshape((masks_features_num, mh * mw))
        
        boxMask1 = np.zeros((H0, W0), dtype= np.uint8)

        for i_idx in indices:
            idx = int(i_idx) if np.ndim(indices) == 1 else int(i_idx[0])
            b = boxes[idx].copy()
            b = clip_boxes(b, (W0, H0))
            x, y, w, h = b
            x_i, y_i, w_i, h_i = map(int, [round(x), round(y), round(w), round(h)])
            sx = ((x_i - ratio_pad[1][0]) / (W0 * ratio_pad[0])) * W0
            sy = ((y_i - ratio_pad[1][1]) / (H0 * ratio_pad[0])) * H0
            ex = ((((x_i + w_i) - ratio_pad[1][0]) / (W0 * ratio_pad[0])) * W0)
            ey = ((((y_i + h_i) - ratio_pad[1][1]) / (H0 * ratio_pad[0])) * H0)
            start = (int(sx), int(sy))
            end = (int(ex), int(ey))
            # print(f'pts : {start} : {end}')
            cv2.rectangle(boxMask1, start, end, (255, 255, 255), -1)
            coeff = np.array(masks[idx], dtype=np.float32).reshape(1, -1)
            matmul_res = (coeff @ proto).reshape(mh, mw)
            sigmoid_mask = sigmoid(matmul_res)
            resized_mask = cv2.resize(sigmoid_mask, (iw, ih), interpolation=cv2.INTER_LANCZOS4)
            scaled_mask = scale_image2(resized_mask, (H0, W0), ratio_pad)
            full_mask = (scaled_mask > mask_threshold).astype(np.uint8) * 255
            crop = full_mask
        crop = cv2.bitwise_and(crop, boxMask1)
        return crop
    
def is_black_image(image):
    return np.count_nonzero(image) == 0

def point_to_json(image, file_name, image_height, image_width):
    if is_black_image(image):
        points = []
        doc = {
            "Filename": file_name,
            "imageHeight": image_height,
            "imageWidth": image_width,
            "points": points
        }
        return doc

    if image is None or image.size == 0:
        print("Image not found or empty!")
        return None

    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = []
    for pt in contours:
        points.append(pt)
    doc = {
        "Filename": file_name,
        "imageHeight": image_height,
        "imageWidth": image_width,
        "points": points
    }
    return doc
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def roiDetect(triton_client, inputpath, jsonpath, invert):
    fjson = []
    i = 0
    model = AutoBackendOnnx(task="SEGMENT",
                        input_size=(2016, 2016),
                        stride=32,
                        class_names={i: f"cls{i}"} )
    for fn in os.listdir(inputpath):
        if fn[-4:] == '.png':
            print(f'Processing : {fn}')
            img = cv2.imread(os.path.join(inputpath, fn))
            if invert:
                img = cv2.bitwise_not(img)
            imageList = preprocessing(img)
            maskList = []
            for im in imageList:
                results = model.predict_once(triton_client, im, conf=0.15, iou=0.45, mask_threshold=0.5, conversion_code=-1, verbose=True)
                maskList.append(results)
            im = cv2.vconcat(maskList)
            contours, hirearchy = cv2.findContours(
                im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, contours, -1,
                            (0, 0, 255), -1)
            height = im.shape[0]
            width = im.shape[1]
            docc = point_to_json(im, fn, height, width)
            # cv2.imwrite(f'mask/{fn}', img)
            fjson.append(docc)
    with open(jsonpath, 'w') as f:
        json.dump(fjson, f, indent=4, cls = NumpyEncoder)
    return

def roiDetect_wc(triton_client, inputpath, jsonpath, invert):
    fjson = []
    i = 0
    model = AutoBackendOnnx(task="SEGMENT",
                        input_size=(2016, 2016),
                        stride=32,
                        class_names={i: f"cls{i}"} )
    for fn in os.listdir(inputpath):
        if fn[-4:] == '.png':
            print(f'Processing : {fn}')
            img = cv2.imread(os.path.join(inputpath, fn))
            if invert:
                img = cv2.bitwise_not(img)
            results = model.predict_once(triton_client, img, conf=0.15, iou=0.45, mask_threshold=0.5, conversion_code=-1, verbose=True)
            height = img.shape[0]
            width = img.shape[1]
            docc = point_to_json(results, fn, height, width)
            fjson.append(docc)
    with open(jsonpath, 'w') as f:
        json.dump(fjson, f, indent=4, cls = NumpyEncoder)
    return

if __name__ == "__main__":
    jsonpath = 'Z:/RIL/FinalPOD3-9-25/All Test Cases/PipeImages/New folder/enhanced_segment.json'
    inputpath = "Z:/RIL/FinalPOD3-9-25/All Test Cases/PipeImages/New folder/enhanced/"
    invert = False
    triton_client = grpcclient.InferenceServerClient(url="localhost:8001")
    roiDetect(triton_client, inputpath, jsonpath, invert)