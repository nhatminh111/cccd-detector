import os
from typing import Optional

import databases
import numpy as np
import torch
from yolov5 import YOLOv5
import torch.serialization
from fastapi import Depends, File, Form, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from pylibsrtp import Session
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor
import json
import base64
from io import BytesIO
import cv2
from deepface import DeepFace

import sources.Controllers.config as cfg
from sources import app, templates
from sources.Controllers import utils
from sources.Models import models
from sources.Models.database import SQLALCHEMY_DATABASE_URL, SessionLocal, engine
from sources.Models.models import Feedback

""" ---- Setup ---- """
# Init Database
database = databases.Database(SQLALCHEMY_DATABASE_URL)
models.Base.metadata.create_all(bind=engine)


async def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Startup database server before start app
@app.on_event("startup")
async def startup_database():
    await database.connect()


# Shutdown database sever after closed app
@app.on_event("shutdown")
async def shutdown():
    await database.disconnect()


# Custom YOLOv5 wrapper to handle weights_only=False
class CustomYOLOv5(YOLOv5):
    def __init__(self, weights_path, device='cpu'):
        # Temporarily disable weights_only for loading
        import torch.serialization
        original_load = torch.load
        torch.load = lambda *args, **kwargs: original_load(*args, **kwargs, weights_only=False)
        
        try:
            super().__init__(weights_path, device=device)
        finally:
            # Restore original torch.load
            torch.load = original_load

# Init yolov5 model
CORNER_MODEL = CustomYOLOv5(cfg.CORNER_MODEL_PATH, device='cpu')
CONTENT_MODEL = CustomYOLOv5(cfg.CONTENT_MODEL_PATH, device='cpu')
FACE_MODEL = CustomYOLOv5(cfg.FACE_MODEL_PATH, device='cpu')

# Set conf and iou threshold -> Remove overlap and low confident bounding boxes
CONTENT_MODEL.conf = cfg.CONF_CONTENT_THRESHOLD
CONTENT_MODEL.iou = cfg.IOU_CONTENT_THRESHOLD

# CORNER_MODEL.conf = cfg.CONF_CORNER_THRESHOLD
# CORNER_MODEL.iou = cfg.IOU_CORNER_THRESHOLD

# Config directory
UPLOAD_FOLDER = cfg.UPLOAD_FOLDER
SAVE_DIR = cfg.SAVE_DIR
FACE_CROP_DIR = cfg.FACE_DIR

""" ---- ##### -----"""


class feedback_Request(BaseModel):
    content: str
    rating: int

    class Config:
        orm_mode = True


class contact_Request(BaseModel):
    name: str
    email: str
    phone: Optional[str] = None
    message: str

    class Config:
        orm_mode = True


""" Recognizion detected parts in ID """
config = Cfg.load_config_from_name(
    "vgg_seq2seq"
)  # OR vgg_transformer -> acc || vgg_seq2seq -> time
# config = Cfg.load_config_from_file(cfg.OCR_CFG)
# config['weights'] = cfg.OCR_MODEL_PATH
config["cnn"]["pretrained"] = False
config["device"] = cfg.DEVICE
config["predictor"]["beamsearch"] = False
detector = Predictor(config)


@app.get("/")
async def root(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


@app.get("/home")
async def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


@app.get("/id_card")
async def id_extract_page(request: Request):
    return templates.TemplateResponse("idcard.html", {"request": request})


@app.get("/ekyc")
async def ekyc_page(request: Request):
    return templates.TemplateResponse("ekyc.html", {"request": request})


@app.get("/feedback")
async def feedback_page(request: Request):
    return templates.TemplateResponse("feedback.html", {"request": request})


@app.get("/contact")
async def contact_page(request: Request):
    return templates.TemplateResponse("contact.html", {"request": request})


@app.post("/uploader")
async def upload(file: UploadFile = File(...)):
    # Ensure upload folder exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
    # Clean existing files in upload folder
    if os.path.exists(UPLOAD_FOLDER):
        INPUT_IMG = os.listdir(UPLOAD_FOLDER)
        if INPUT_IMG:
            for uploaded_img in INPUT_IMG:
                os.remove(os.path.join(UPLOAD_FOLDER, uploaded_img))

    file_location = f"./{UPLOAD_FOLDER}/{file.filename}"
    contents = await file.read()
    with open(file_location, "wb") as f:
        f.write(contents)

    # Validating file
    INPUT_FILES = os.listdir(UPLOAD_FOLDER)
    if not INPUT_FILES:
        error = "No file uploaded!"
        return JSONResponse(status_code=403, content={"message": error})
    
    INPUT_FILE = INPUT_FILES[0]
    if INPUT_FILE == "NULL":
        os.remove(os.path.join(UPLOAD_FOLDER, INPUT_FILE))
        error = "No file selected!"
        return JSONResponse(status_code=403, content={"message": error})
    elif INPUT_FILE == "WRONG_EXTS":
        os.remove(os.path.join(UPLOAD_FOLDER, INPUT_FILE))
        error = "This file is not supported!"
        return JSONResponse(status_code=404, content={"message": error})

    # return {"Filename": file.filename}
    return await extract_info()


@app.post("/extract")
# @app.api_route("/extract", methods=["GET", "POST"])
async def extract_info(ekyc=False, path_id=None):
    """Check if uploaded image exist"""
    # Ensure upload folder exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    INPUT_IMG = os.listdir(UPLOAD_FOLDER)
    if not INPUT_IMG:
        error = "No image found in upload folder!"
        return JSONResponse(status_code=404, content={"message": error})
    
    if not ekyc:
        img = os.path.join(UPLOAD_FOLDER, INPUT_IMG[0])
    else:
        img = path_id

    CORNER = CORNER_MODEL.predict(img)
    # CORNER.save(save_dir='results/')
    predictions = CORNER.pred[0]
    categories = predictions[:, 5].tolist()  # Class
    if len(categories) != 4:
        error = "Detecting corner failed!"
        return JSONResponse(status_code=401, content={"message": error})
    boxes = utils.class_Order(predictions[:, :4].tolist(), categories)  # x1, x2, y1, y2
    IMG = Image.open(img)
    center_points = list(map(utils.get_center_point, boxes))

    """ Temporary fixing """
    c2, c3 = center_points[2], center_points[3]
    c2_fix, c3_fix = (c2[0], c2[1] + 30), (c3[0], c3[1] + 30)
    center_points = [center_points[0], center_points[1], c2_fix, c3_fix]
    center_points = np.asarray(center_points)
    aligned = utils.four_point_transform(IMG, center_points)
    # Convert from OpenCV to PIL format
    aligned = Image.fromarray(aligned)
    # aligned.save('res.jpg')
    # CORNER.show()

    CONTENT = CONTENT_MODEL.predict(aligned)
    # CONTENT.save(save_dir='results/')
    predictions = CONTENT.pred[0]
    categories = predictions[:, 5].tolist()  # Class
    if 7 not in categories:
        if len(categories) < 9:
            error = "Missing fields! Detecting content failed!"
            return JSONResponse(status_code=402, content={"message": error})
    elif 7 in categories:
        if len(categories) < 10:
            error = "Missing fields! Detecting content failed!"
            return JSONResponse(status_code=402, content={"message": error})

    boxes = predictions[:, :4].tolist()

    """ Non Maximum Suppression """
    boxes, categories = utils.non_max_suppression_fast(np.array(boxes), categories, 0.7)
    boxes = utils.class_Order(boxes, categories)  # x1, x2, y1, y2
    if not os.path.isdir(SAVE_DIR):
        os.mkdir(SAVE_DIR)
    else:
        for f in os.listdir(SAVE_DIR):
            os.remove(os.path.join(SAVE_DIR, f))

    # Ensure save directory exists
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    for index, box in enumerate(boxes):
        left, top, right, bottom = box
        if 5 < index < 9:
            # right = c3[0]
            right = right + 100
        cropped_image = aligned.crop((left, top, right, bottom))
        # Convert RGBA to RGB before saving as JPEG
        if cropped_image.mode == 'RGBA':
            cropped_image = cropped_image.convert('RGB')
        cropped_image.save(os.path.join(SAVE_DIR, f"{index}.jpg"))

    FIELDS_DETECTED = []  # Collecting all detected parts
    for idx, img_crop in enumerate(sorted(os.listdir(SAVE_DIR))):
        if idx > 0:
            img_ = Image.open(os.path.join(SAVE_DIR, img_crop))
            s = detector.predict(img_)
            FIELDS_DETECTED.append(s)

    if 7 in categories:
        FIELDS_DETECTED = (
            FIELDS_DETECTED[:6]
            + [FIELDS_DETECTED[6] + ", " + FIELDS_DETECTED[7]]
            + [FIELDS_DETECTED[8]]
        )

    response = {"data": FIELDS_DETECTED}

    response = jsonable_encoder(response)
    return JSONResponse(content=response)


@app.post("/download")
async def download(file: str = Form(...)):
    if file != "undefined":
        noti = "Download file successfully!"
        return JSONResponse(status_code=201, content={"message": noti})
    else:
        error = "No file to download!"
        return JSONResponse(status_code=405, content={"message": error})


@app.post("/feedback")
async def save_feedback(
    content: str = Form(...), rating: int = Form(...), db: Session = Depends(get_db)
):
    feedback = Feedback()
    feedback.content = content
    feedback.rating = rating
    db.add(feedback)
    db.commit()

    response = {"code": "200", "content": "save successfully"}

    return JSONResponse(content=response)


@app.post("/contact")
async def contact(request: contact_Request):
    # print(request.name)
    pass


@app.post("/ekyc/uploader")
async def get_id_card(id: UploadFile = File(...), img: UploadFile = File(...)):
    # Ensure upload folder exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
    # Clean existing files in upload folder
    if os.path.exists(UPLOAD_FOLDER):
        INPUT_IMG = os.listdir(UPLOAD_FOLDER)
        if INPUT_IMG:
            for uploaded_img in INPUT_IMG:
                os.remove(os.path.join(UPLOAD_FOLDER, uploaded_img))

    id_location = f"./{UPLOAD_FOLDER}/{id.filename}"
    id_contents = await id.read()

    with open(id_location, "wb") as f:
        f.write(id_contents)

    img_location = f"./{UPLOAD_FOLDER}/{img.filename}"
    img_contents = await img.read()
    with open(img_location, "wb") as f_:
        f_.write(img_contents)

    # Validating file
    INPUT_FILE = os.listdir(UPLOAD_FOLDER)
    if "NULL_1" in INPUT_FILE and "NULL_2" not in INPUT_FILE:
        for uploaded_img in os.listdir(UPLOAD_FOLDER):
            os.remove(os.path.join(UPLOAD_FOLDER, uploaded_img))
        error = "Missing ID card image!"
        return JSONResponse(status_code=410, content={"message": error})
    elif "NULL_2" in INPUT_FILE and "NULL_1" not in INPUT_FILE:
        for uploaded_img in os.listdir(UPLOAD_FOLDER):
            os.remove(os.path.join(UPLOAD_FOLDER, uploaded_img))
        error = "Missing person image!"
        return JSONResponse(status_code=411, content={"message": error})
    elif "NULL_1" in INPUT_FILE and "NULL_2" in INPUT_FILE:
        for uploaded_img in os.listdir(UPLOAD_FOLDER):
            os.remove(os.path.join(UPLOAD_FOLDER, uploaded_img))
        error = "Missing ID card and person images!"
        return JSONResponse(status_code=412, content={"message": error})
    else:
        id_name = id.filename.split(".")
        new_id_name = f"./{UPLOAD_FOLDER}/id.{id_name[-1]}"
        os.rename(id_location, new_id_name)
        img_name = img.filename.split(".")
        new_img_name = f"./{UPLOAD_FOLDER}/person.{img_name[-1]}"
        os.rename(img_location, new_img_name)

    FACE = FACE_MODEL.predict(new_img_name)
    predictions = FACE.pred[0]
    categories = predictions[:, 5].tolist()  # Class
    if 0 not in categories:
        error = "No face detected!"
        return JSONResponse(status_code=413, content={"message": error})
    elif categories.count(0) > 1:
        error = "Multiple faces detected!"
        return JSONResponse(status_code=414, content={"message": error})

    boxes = predictions[:, :4].tolist()

    """ Non Maximum Suppression """
    # boxes, categories = utils.non_max_suppression_fast(np.array(boxes), categories, 0.7)

    # Ensure face directory exists
    os.makedirs(FACE_CROP_DIR, exist_ok=True)
    
    # Clean existing files
    for f in os.listdir(FACE_CROP_DIR):
        os.remove(os.path.join(FACE_CROP_DIR, f))

    FACE_IMG = Image.open(new_img_name)
    # left, top, right, bottom = boxes[0]
    cropped_image = FACE_IMG.crop((boxes[0]))
    # Convert RGBA to RGB before saving as JPEG
    if cropped_image.mode == 'RGBA':
        cropped_image = cropped_image.convert('RGB')
    cropped_image.save(os.path.join(FACE_CROP_DIR, "face_crop.jpg"))

    return await extract_info(ekyc=True, path_id=new_id_name)


# New API endpoint for Node.js integration
@app.post("/api/ocr/process")
async def process_cccd_api(front_image: UploadFile = File(...), back_image: UploadFile = File(None)):
    """
    API endpoint for Node.js backend to call Python OCR
    Returns structured CCCD data
    """
    try:
        # Ensure upload folder exists
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        
        # Clean existing files
        if os.path.exists(UPLOAD_FOLDER):
            for f in os.listdir(UPLOAD_FOLDER):
                os.remove(os.path.join(UPLOAD_FOLDER, f))
        
        # Save front image
        front_filename = front_image.filename or "front_image.jpg"
        front_location = f"./{UPLOAD_FOLDER}/front_{front_filename}"
        front_contents = await front_image.read()
        with open(front_location, "wb") as f:
            f.write(front_contents)
        
        # Save back image if provided
        back_location = None
        if back_image:
            back_filename = back_image.filename or "back_image.jpg"
            back_location = f"./{UPLOAD_FOLDER}/back_{back_filename}"
            back_contents = await back_image.read()
            with open(back_location, "wb") as f:
                f.write(back_contents)
        
        # Process with existing extract_info function
        result = await extract_info(ekyc=True, path_id=front_location)
        
        # Clean up uploaded files
        try:
            os.remove(front_location)
            if back_location and os.path.exists(back_location):
                os.remove(back_location)
        except:
            pass
        
        # Handle JSONResponse object
        if hasattr(result, 'body'):
            # It's a JSONResponse, extract the content
            import json
            result_data = json.loads(result.body.decode())
        else:
            # It's already a dict
            result_data = result
        
        # Return in format expected by Node.js
        if result_data.get('message') == 'success':
            return {
                "message": "success",
                "extracted_data": result_data.get('extracted_data', {}),
                "raw_ocr_text": result_data.get('raw_ocr_text', ''),
                "processing_info": result_data.get('processing_info', {})
            }
        else:
            return {
                "message": "error",
                "error": result_data.get('error', 'Unknown error'),
                "extracted_data": {},
                "raw_ocr_text": ""
            }
        
    except Exception as e:
        return JSONResponse(
            status_code=500, 
            content={"error": f"OCR processing failed: {str(e)}"}
        )


@app.get("/api/ocr/health")
async def health_check():
    """Health check endpoint for Node.js"""
    return {"status": "ok", "message": "Python OCR service is running"}


# New API endpoint for Frontend direct integration
@app.post("/api/cccd/extract")
async def extract_cccd_frontend(front_image: UploadFile = File(...), back_image: UploadFile = File(None)):
    """
    API endpoint for Frontend to call Python OCR directly
    Returns structured CCCD data in format expected by frontend
    """
    try:
        # Ensure upload folder exists
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        
        # Clean existing files
        if os.path.exists(UPLOAD_FOLDER):
            for f in os.listdir(UPLOAD_FOLDER):
                os.remove(os.path.join(UPLOAD_FOLDER, f))
        
        # Save front image
        front_filename = front_image.filename or "front_image.jpg"
        front_location = f"./{UPLOAD_FOLDER}/front_{front_filename}"
        front_contents = await front_image.read()
        with open(front_location, "wb") as f:
            f.write(front_contents)
        
        # Save back image if provided
        back_location = None
        if back_image:
            back_filename = back_image.filename or "back_image.jpg"
            back_location = f"./{UPLOAD_FOLDER}/back_{back_filename}"
            back_contents = await back_image.read()
            with open(back_location, "wb") as f:
                f.write(back_contents)
        
        # Process with existing extract_info function
        result = await extract_info(ekyc=True, path_id=front_location)
        
        # Clean up uploaded files
        try:
            os.remove(front_location)
            if back_location and os.path.exists(back_location):
                os.remove(back_location)
        except:
            pass
        
        # Handle JSONResponse object
        if hasattr(result, 'body'):
            # It's a JSONResponse, extract the content
            import json
            result_data = json.loads(result.body.decode())
        else:
            # It's already a dict
            result_data = result
        
        # Check if extraction was successful
        if 'data' in result_data and isinstance(result_data['data'], list) and len(result_data['data']) >= 8:
            # Parse the FIELDS_DETECTED array into structured data
            fields = result_data['data']
            
            # Map the fields to our expected structure
            # Based on the original code, the fields are in this order:
            # 0: number, 1: full_name, 2: dob, 3: gender, 4: nationality, 5: place_of_origin, 6: place_of_residence, 7: expiry_date
            extracted_data = {
                "number": fields[0] if len(fields) > 0 else "",
                "full_name": fields[1] if len(fields) > 1 else "",
                "dob": fields[2] if len(fields) > 2 else "",
                "gender": fields[3] if len(fields) > 3 else "",
                "nationality": fields[4] if len(fields) > 4 else "",
                "place_of_origin": fields[5] if len(fields) > 5 else "",
                "place_of_residence": fields[6] if len(fields) > 6 else "",
                "expiry_date": fields[7] if len(fields) > 7 else ""
            }
            
            # Get face image if available
            face_image_path = ""
            if os.path.exists(FACE_CROP_DIR):
                face_files = [f for f in os.listdir(FACE_CROP_DIR) if f.endswith('.jpg')]
                if face_files:
                    face_image_path = f"/static/face/{face_files[0]}"
            
            return {
                "success": True,
                "message": "CCCD extraction successful",
                "data": extracted_data,
                "raw_ocr_text": " | ".join(fields),  # Join all fields as raw text
                "processing_info": {
                    "fields_detected": len(fields),
                    "total_expected": 8
                },
                "face_image": face_image_path,
                "source": "python_ocr"
            }
        else:
            error_msg = result_data.get('message', 'Failed to extract CCCD data')
            return {
                "success": False,
                "message": "CCCD extraction failed",
                "error": error_msg,
                "data": {},
                "source": "python_ocr"
            }
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in extract_cccd_frontend: {error_details}")
        
        return JSONResponse(
            status_code=500, 
            content={
                "success": False,
                "message": "OCR processing failed",
                "error": f"OCR processing failed: {str(e)}",
                "data": {},
                "source": "python_ocr",
                "debug": error_details
            }
        )


@app.post("/api/compare-faces")
async def compare_faces(face_image: UploadFile = File(...), camera_image: UploadFile = File(...)):
    """
    API endpoint to compare two face images using DeepFace
    Returns similarity score and match result
    """
    try:
        # Save uploaded images temporarily
        face_temp_path = f"./{UPLOAD_FOLDER}/face_temp.jpg"
        camera_temp_path = f"./{UPLOAD_FOLDER}/camera_temp.jpg"
        
        # Save face image
        face_contents = await face_image.read()
        with open(face_temp_path, "wb") as f:
            f.write(face_contents)
        
        # Save camera image
        camera_contents = await camera_image.read()
        with open(camera_temp_path, "wb") as f:
            f.write(camera_contents)
        
        # Use DeepFace to compare faces
        try:
            # Verify faces using DeepFace
            result = DeepFace.verify(
                img1_path=face_temp_path,
                img2_path=camera_temp_path,
                model_name='Facenet',  # You can change to 'VGG-Face', 'OpenFace', 'DeepFace', 'DeepID', 'ArcFace', 'Dlib'
                distance_metric='cosine',  # You can change to 'euclidean', 'euclidean_l2'
                detector_backend='opencv'  # You can change to 'mtcnn', 'retinaface', 'mediapipe', 'ssd', 'dlib'
            )
            
            # Clean up temporary files
            try:
                os.remove(face_temp_path)
                os.remove(camera_temp_path)
            except:
                pass
            
            # Extract results - DeepFace returns verified boolean and distance
            is_match = result['verified']  # This is the official result from DeepFace
            distance = result['distance']  # Lower distance = more similar
            
            # For cosine distance: 0 = identical, 1 = completely different
            # Convert to confidence: 1 - distance (higher confidence = more similar)
            confidence = 1 - distance
            
            # Use DeepFace's built-in threshold for final decision
            # DeepFace already applies appropriate thresholds internally
            final_match = is_match
            
            return {
                "success": True,
                "is_match": final_match,
                "confidence": float(confidence),
                "distance": float(distance),
                "threshold": "DeepFace built-in",
                "model": "Facenet",
                "message": f"Face comparison completed. {'✅ Match' if final_match else '❌ No match'} (Confidence: {confidence:.2f})"
            }
            
        except Exception as face_error:
            # Clean up temporary files
            try:
                os.remove(face_temp_path)
                os.remove(camera_temp_path)
            except:
                pass
            
            return {
                "success": False,
                "error": f"Face comparison failed: {str(face_error)}",
                "is_match": False,
                "confidence": 0.0
            }
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": f"Face comparison service failed: {str(e)}",
                "is_match": False,
                "confidence": 0.0
            }
        )
