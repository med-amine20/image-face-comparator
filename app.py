# pylint: disable=no-member
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from PIL import Image
import os
import base64
from io import BytesIO
import logging
from deepface import DeepFace
import warnings
import tensorflow as tf
import numpy as np
# --- CONFIG ---
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Logs
logging.basicConfig(level=logging.INFO)

# Supprimer warnings inutiles TensorFlow
warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

# --- UTILS ---
def allowed_file(filename):
    """Vérifie si l'extension est valide"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def pil_to_base64(img):
    """Conversion image PIL -> Base64"""
    buffer = BytesIO()
    img.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode()

def images_identiques(img1_path, img2_path):
    """Comparaison pixel à pixel"""
    img1 = Image.open(img1_path).convert('RGB')
    img2 = Image.open(img2_path).convert('RGB')
    if img1.size != img2.size:
        return False
    return (np.array(img1) == np.array(img2)).all()

def analyser_faces_deepface(img1_path, img2_path,
                            model_name='Facenet', distance_metric='cosine', threshold=0.4):
    """
    Analyse et comparaison de visages avec DeepFace.
    threshold: distance maximale pour considérer que c'est la même personne
    """
    try:
        result = DeepFace.verify(img1_path, img2_path,
                                 model_name=model_name,
                                 distance_metric=distance_metric,
                                 enforce_detection=True)

        pil1 = Image.open(img1_path).convert('RGB')
        pil2 = Image.open(img2_path).convert('RGB')

        score = round((1 - result['distance']) * 100, 2)  # plus intuitif: 100% = identique
        meme_personne = result['verified']

        return pil_to_base64(pil1), pil_to_base64(pil2), meme_personne, score

    except Exception as e:
        raise RuntimeError(f"Erreur DeepFace: {str(e)}")

# --- ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/compare', methods=['POST'])
def compare():
    try:
        if 'image1' not in request.files or 'image2' not in request.files:
            return jsonify({'error': 'Veuillez uploader deux images.'}), 400

        file1 = request.files['image1']
        file2 = request.files['image2']

        if not (file1 and allowed_file(file1.filename)) or not (file2 and allowed_file(file2.filename)):
            return jsonify({'error': 'Format de fichier invalide. Formats acceptés: jpg, jpeg, png'}), 400

        filename1 = secure_filename(file1.filename)
        filename2 = secure_filename(file2.filename)

        path1 = os.path.join(app.config['UPLOAD_FOLDER'], filename1)
        path2 = os.path.join(app.config['UPLOAD_FOLDER'], filename2)

        file1.save(path1)
        file2.save(path2)

        # Ensure we return Python bool, not numpy.bool_
        result_pixel = bool(images_identiques(path1, path2))
        img1_base64, img2_base64, meme_personne, score = analyser_faces_deepface(path1, path2)
        meme_personne = bool(meme_personne)

        return jsonify({
            'pixel_identique': result_pixel,
            'meme_personne': meme_personne,
            'score_similarite': score,
            'img1': img1_base64,
            'img2': img2_base64
        })

    except Exception as e:
        logging.exception("Erreur lors de la comparaison")
        return jsonify({'error': str(e)}), 500

# --- MAIN ---
if __name__ == '__main__':
    app.run(debug=True)
