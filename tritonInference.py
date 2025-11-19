import os
import cv2
import json
import torch
import numpy as np
import torchvision
import tritonclient.grpc as grpcclient
from tritonclient.grpc import InferInput, InferRequestedOutput
import matplotlib.pyplot as plt

INPUT_PATH = "Z:/HMEL-RT/TEST FILMS 12112025/GAN_Generated/inv/"
OUTPUT_PATH = "Z:/HMEL-RT/TEST FILMS 12112025/GAN_Generated/outputresize/"

class Detection:
    def __init__(self, box, conf, class_id):
        self.box = box
        self.conf = conf
        self.classId = class_id

def rescaling(detections, original_image_shape, newImageShape, conf_threshold, normalized, fn):
    pointsConf = []
    confff = []
    classids = []
    coor = []
    for detection in detections:
        xcenter = detection.box[0]
        ycenter = detection.box[1]
        width = detection.box[2]
        height = detection.box[3]
        confidence = detection.conf
        classId = detection.classId
        orgImgShape = original_image_shape
        if newImageShape[0] < newImageShape[1]:
            padval = (newImageShape[1] - newImageShape[0]) / 2 
            newxcenter = float(xcenter - padval)
            ncx = float(newxcenter/newImageShape[0])
            ncy = float(ycenter/newImageShape[1])
            nw = float(width/newImageShape[0])
            nh = float(height/newImageShape[1])
            x = int(round((ncx * orgImgShape[0])))
            y = int(round((ncy * orgImgShape[1])))
            x1 = int(round((nw * orgImgShape[0])))
            y1 = int(round((nh * orgImgShape[1])))
        if newImageShape[0] > newImageShape[1]:
            padval = (newImageShape[0] - newImageShape[1]) / 2
            newycenter = float(ycenter - padval)
            ncx = float(xcenter / newImageShape[0])
            ncy = float(newycenter / newImageShape[1])
            nw = float(width/newImageShape[0])
            nh = float(height/newImageShape[1])
            x = int(round((ncx * orgImgShape[0])))
            y = int(round((ncy * orgImgShape[1])))
            x1 = int(round((nw * orgImgShape[0])))
            y1 = int(round((nh * orgImgShape[1])))
        if not (normalized):
            if confidence > conf_threshold:
                confff.append(confidence)
                pointsConf.append([x, y, nw * orgImgShape[0], nh * orgImgShape[1]])
                classids.append(classId)
        if normalized:
            if confidence > conf_threshold:
                confff.append(confidence)
                pointsConf.append([(ncx), (ncy), nw, nh])
                # pointsConf.append([(ncx + (nw/2)), (ncy + (nh/2)), nw, nh]) #for ril coordinates uncomment
                classids.append(classId)
    resultImg = cv2.imread(os.path.join(INPUT_PATH, fn))
    print(f'Total Detection : {len(pointsConf)}')
    for k in range(len(pointsConf)):
        # print(pointsConf)
        # print(f'startpnt : {int(pointsConf[k][0]* orgImgShape[0]), int(pointsConf[k][1]*orgImgShape[1])}')
        startPnt = (int(pointsConf[k][0]), int(pointsConf[k][1]))
        # endPnt = (int(((pointsConf[k][0]+pointsConf[k][2])), int(((pointsConf[k][1]+pointsConf[k][3])))))
        endPnt = (int(pointsConf[k][0] + pointsConf[k][2]), int(pointsConf[k][1] + pointsConf[k][3]))
        print(f'start : {startPnt}, end : {endPnt}, imag : {resultImg.shape}')
        # cv2.rectangle(resultImg, startPnt, endPnt, (132, 21, 110), 1)
        if int(classids[k]) == 0:
            cv2.rectangle(resultImg, startPnt, endPnt, (0, 0, 255), 2)
        if int(classids[k]) == 1:
            cv2.rectangle(resultImg, startPnt, endPnt, (255, 0, 0), 2)
        if int(classids[k]) == 2:
            cv2.rectangle(resultImg, startPnt, endPnt, (0, 255, 0), 2)
        if int(classids[k]) == 3:
            cv2.rectangle(resultImg, startPnt, endPnt, (132, 21, 110), 2)
        if int(classids[k]) == 4:
            cv2.rectangle(resultImg, startPnt, endPnt, (255, 21, 255), 2)
    for k in range(len(pointsConf)):
        coordinateData = {
            "class_id" : float(classids[k]),
            "confidence" : confff[k],
            "img_height" : orgImgShape[1],
            "img_width" : orgImgShape[0],
            "relative_coordinates" : {
                "startX" : pointsConf[k][0],
                "startY" : pointsConf[k][1],
                "height" : pointsConf[k][3],
                "width" : pointsConf[k][2]
            }
        }
        coor.append(coordinateData)
    cv2.imwrite(os.path.join(OUTPUT_PATH, fn), resultImg)
    return coor

def get_best_class_info(logits, num_classes):
    class_scores = logits[5:5 + num_classes]
    class_id = int(np.argmax(class_scores))
    obj_conf = class_scores[class_id]
    return obj_conf, class_id

def postprocessing(resized_image_shape, original_image_shape, output_tensor, newImageShape, conf_threshold, iou_threshold, normalized, fn):
    
    output = output_tensor
    output = np.array(output)
    
    output_shape = output.shape

    num_classes = output_shape[2] - 5
    predictions = output[0]

    boxes = []
    confs = []
    class_ids = []

    for pred in predictions:
        cls_conf = pred[4]
        if cls_conf > conf_threshold:
            center_x, center_y, width, height = map(int, pred[0:4])
            left = center_x - width // 2
            top = center_y - height // 2

            obj_conf, class_id = get_best_class_info(pred, num_classes)
            confidence = cls_conf * obj_conf

            boxes.append([left, top, width, height])
            confs.append(float(confidence))
            class_ids.append(class_id)
    indices = cv2.dnn.NMSBoxes(boxes, confs, conf_threshold, iou_threshold)
    detections = []

    for i in indices:
        i = i[0] if isinstance(i, (list, np.ndarray)) else i
        box = boxes[i]
        conf = confs[i]
        class_id = class_ids[i]
        det = Detection(box, conf, class_id)
        detections.append(det)
    jsonOutput = rescaling(detections, original_image_shape, newImageShape, conf_threshold, normalized, fn)
    return jsonOutput

def preprocessing(img, model_size):
        try:
            orgshape = img.shape
            newshape = model_size
            if orgshape[0] < model_size:
                pus = (((model_size - orgshape[0]) / orgshape[0]) * orgshape[1]) + orgshape[1]
                resizeheight = model_size
                resizewidth = round(pus)
                img = cv2.resize(img, (resizewidth, resizeheight))
                orgshape = img.shape
            iii = img
            r = min(float(newshape/orgshape[1]),float(newshape/orgshape[0]))
            r = min(r, 1.0)
            newUnpad = [int(round(float(orgshape[1] * r))), int(round(float(orgshape[0] * r)))]
            dw = float(newshape - newUnpad[0])
            dh = float(newshape - newUnpad[1])
            dw = float(dw / 2.0)
            dh = float(dh / 2.0)            
            if ((orgshape[1] != newUnpad[0]) and (orgshape[0] != newUnpad[1])):
                iii = cv2.resize(img, (newUnpad[0], newUnpad[1]))
            top = int(round(dh - 0.1))
            bottom = int(round(dh + 0.1))
            left = int(round(dw - 0.1))
            right = int(round(dw + 0.1))
            iii = cv2.copyMakeBorder(iii, top, bottom, left, right, cv2.BORDER_CONSTANT, value = [114, 114, 114])
            floatImage = iii.astype(np.float32)
            return floatImage, newUnpad
        except Exception as e:
            return f'Exception : {e}'

def loadingInput(inputImage, modelsize):
    inputImage = cv2.cvtColor(inputImage, cv2.COLOR_BGR2RGB)
    inputtensor, newpat = preprocessing(inputImage, modelsize)
    np_array = inputtensor
    tensor = torch.from_numpy(np_array) 
    tensor = tensor.permute(2, 0, 1)
    tensor = tensor.unsqueeze(0)
    inTensor = tensor.numpy()
    normtensor = inTensor / 255.0
    return normtensor, newpat

def forwardPass(triton_client, input_data, model_name = "model1"):
    model_name = model_name
    input_name = "images"
    output_name = "output0"
    inputs = []
    inputs.append(InferInput(input_name, input_data.shape, "FP32"))
    inputs[0].set_data_from_numpy(input_data)
    outputs = []
    outputs.append(InferRequestedOutput(output_name))
    response = triton_client.infer(model_name=model_name, inputs=inputs, outputs=outputs)
    return response

def inference(triton_client, inputImage, model_name, modelsize, conf, iou, norm, fn):
    inputTensor, padvalue = loadingInput(inputImage, modelsize)
    response = forwardPass(triton_client, inputTensor, model_name)
    output_data = response.as_numpy("output0")
    detections = postprocessing(
        resized_image_shape=(modelsize, modelsize),
        original_image_shape=(inputImage.shape[1], inputImage.shape[0]),
        output_tensor=output_data ,
        newImageShape = padvalue,
        conf_threshold=conf,
        iou_threshold=iou,
        normalized=norm,
        fn = fn)
    return detections

def detectDefect(triton_client, inputPath, jsonpath, invertflag):
    modelsize = 2016
    jsondata_model1 = {}
    jsondata_model2 = {}
    jsondata_model3 = {}
    jsondata_model4 = {}
    
    for fn in os.listdir(inputPath):
        if fn[-4:] == '.png' or fn[-4:] == '.PNG':
            print(f'Processing Defect : {fn}')
            model_name1 = "model1"
            inputImage = cv2.imread(os.path.join(inputPath, fn), cv2.IMREAD_COLOR)
            if invertflag:
                inputImage = cv2.bitwise_not(inputImage)
            # detections1 = inference(triton_client, inputImage, model_name1, modelsize, 0.15, 0.45, False, fn)
            # jsondata_model1[fn] = detections1
            
            # model_name2 = "model2"
            # detections2 = inference(triton_client, inputImage, model_name2, modelsize, 0.25, 0.45, False, fn)
            # jsondata_model2[fn] = detections2
                        
            # model_name3 = "model3"
            # detections3 = inference(triton_client, inputImage, model_name3, modelsize, 0.15, 0.45, False, fn)
            # jsondata_model3[fn] = detections3
                        
            model_name4 = "model4"
            detections4 = inference(triton_client, inputImage, model_name4, modelsize, 0.25, 0.45, False, fn)
            jsondata_model4[fn] = detections4
            
    multipleModelJson = {
        'model0': jsondata_model1,
        'model1': jsondata_model2,
        'model2': jsondata_model3,
        'model3': jsondata_model4
    }           
    try:
        with open(jsonpath, "w") as outfile:
            json.dump(multipleModelJson, outfile, indent=4)
    except Exception as e:
        raise e

def iqiDetect(triton_client, inputPath, jsonpath, invertflag):
    modelsize = 1024
    jsondata_model5 = {}
    
    for fn in os.listdir(inputPath):
        if fn[-4:] == '.png' or fn[-4:] == '.PNG':
            print(f'Processing IQI : {fn}')
            model_name1 = "model5"
            inputImage = cv2.imread(os.path.join(inputPath, fn), cv2.IMREAD_COLOR)
            if invertflag:
                inputImage = cv2.bitwise_not(inputImage)
            detections1 = inference(triton_client, inputImage, model_name1, modelsize, 0.25, 0.45, True, fn)
            jsondata_model5[fn] = detections1
    try:
        with open(jsonpath, "w") as outfile:
            json.dump(jsondata_model5, outfile, indent=4)
    except Exception as e:
        msg = f"Error writing intermediate results: {e}"
        raise msg

if __name__ == "__main__":
    triton_client = grpcclient.InferenceServerClient(url="localhost:8001")
    input = INPUT_PATH
    model_output_path = "Z:/Input.json"
    # model_output_path_iqi = "Z:/HMEL-RT/Demo-M3_iqi.json"  
    detectDefect(triton_client, input, model_output_path, invertflag = False)
    # iqiDetect(triton_client, input, model_output_path_iqi, invertflag = True)