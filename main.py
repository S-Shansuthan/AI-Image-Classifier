from io import BytesIO

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    decode_predictions,
    preprocess_input,
)

app = FastAPI(title='AI Image Classifier API')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

print('Loading AI model...')
MODEL = MobileNetV2(weights='imagenet')
print('Model ready!')


def preprocess_image(image: Image.Image):
    """Resize and prepare the uploaded image for MobileNetV2.
    
    The model always expects a 224x224 RGB image as a number array.
    preprocess_input() normalises the pixel values to the range the model was trained on.
    """
    image = image.convert('RGB')
    image = image.resize((224, 224))
    arr = np.array(image)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)  # add a batch dimension: (1, 224, 224, 3)


@app.post('/api/classify')
async def classify(file: UploadFile = File(...)):
    """Receive an image file from the browser and return the top 3 AI predictions.
    
    How it connects to the frontend:
    - index.html sends a POST request to http://localhost:8000/api/classify
    - This function receives that request, processes the image, and returns JSON
    - The browser reads that JSON and displays the results on the page
    """
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail='Please upload an image file.')

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))
        processed_image = preprocess_image(image)
        predictions = MODEL.predict(processed_image)
        decoded = decode_predictions(predictions, top=3)[0]
        return {
            'predictions': [
                {'label': label, 'score': float(score * 100)}
                for (_, label, score) in decoded
            ]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Error classifying image: {str(e)}')


if __name__ == '__main__':
    print('Starting server at http://localhost:8000')
    print('Open index.html in your browser to use the app.')
    uvicorn.run(app, host='0.0.0.0', port=8000)
