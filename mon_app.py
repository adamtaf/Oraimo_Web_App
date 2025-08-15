from flask import Flask, request, jsonify, send_file, render_template
from ultralytics import YOLO
import os
from PIL import Image
import io

app = Flask(__name__)

# Mapping des modèles selon la notation best_versiondeyolo_dataset.pt
MODEL_MAPPING = {
    'YOLOv8': {
        '1500': 'best_8_1500.pt',
        '3000': 'best_8_3000.pt', 
        '5400': 'best_8_5403.pt'  # Note: fichier 5403 au lieu de 5400
    },
    'YOLOv9': {
        '1500': 'best_9_1500.pt',
        '3000': 'best_9_3000.pt',
        '5400': 'best_9_5403.pt'
    },
    'YOLOv10': {
        '1500': 'best_10_1500.pt',
        '3000': 'best_10_3000.pt',
        '5400': 'best_10_5403.pt'
    },
    'YOLOv11': {
        '1500': 'best_11_1500.pt',
        '3000': 'best_11_3000.pt',
        '5400': 'best_11_5403.pt'
    }
}

# Mapping des dossiers de validation
DATASET_VALID_PATHS = {
    '1500': '1500/valid',  # Si le dossier 1500 existe
    '3000': '3000/valid',
    '5400': '5403/valid'
}

# Cache pour les modèles chargés
loaded_models = {}

def get_model(model_name, dataset):
    """Charge et retourne le modèle YOLO correspondant"""
    model_key = f"{model_name}_{dataset}"
    
    if model_key not in loaded_models:
        if model_name in MODEL_MAPPING and dataset in MODEL_MAPPING[model_name]:
            model_path = MODEL_MAPPING[model_name][dataset]
            if os.path.exists(model_path):
                loaded_models[model_key] = YOLO(model_path)
            else:
                return None, f"Fichier modèle {model_path} non trouvé"
        else:
            return None, f"Modèle {model_name} avec dataset {dataset} non configuré"
    
    return loaded_models[model_key], None

@app.route('/')
def accueil():
    return render_template('index.html')

@app.route('/test')
def test_page():
    return render_template('test.html')

@app.route('/api/train_model', methods=['POST'])
def train_model():
    """Teste un modèle sur son dataset de validation et retourne les vraies métriques"""
    model_name = request.form.get('model')
    dataset = request.form.get('dataset')
    
    # Charge le modèle correspondant
    model, error = get_model(model_name, dataset)
    if error:
        return jsonify({'error': error}), 400
    
    # Vérifie si le dossier de validation existe
    valid_path = DATASET_VALID_PATHS.get(dataset)
    if not valid_path or not os.path.exists(valid_path):
        return jsonify({'error': f'Dossier de validation pour dataset {dataset} non trouvé'}), 400
    
    try:
        # Teste le modèle sur le dataset de validation
        # Correction pour le dataset 5400 qui s'appelle 5403
        data_yaml_path = f"{dataset}/data.yaml" if dataset != '5400' else "5403/data.yaml"
        results = model.val(data=data_yaml_path)
        
        # Extrait les métriques depuis les résultats
        metrics = results.results_dict
        
        # Extrait les métriques par classe
        class_metrics = {}
        class_names = ['Cannon 18D OCW5183EC53', 'Halo 2s OEPE21P', 'Halo Lite OEP320']
        
        # Debug: afficher toutes les clés disponibles
        print("Clés disponibles dans metrics:", list(metrics.keys()))
        
        # Chercher les clés qui contiennent les métriques par classe
        for key in metrics.keys():
            if 'mAP50' in key and '(' in key:
                print(f"Trouvé clé mAP50: {key} = {metrics[key]}")
            if 'mAP50-95' in key and '(' in key:
                print(f"Trouvé clé mAP50-95: {key} = {metrics[key]}")
        
        for i, class_name in enumerate(class_names):
            # Essayer différentes clés possibles pour les métriques par classe
            possible_keys = [
                f'metrics/mAP50(B)/{i}',
                f'metrics/mAP50/{i}',
                f'mAP50(B)/{i}',
                f'mAP50/{i}',
                f'metrics/mAP50(B)',
                f'metrics/mAP50'
            ]
            
            mAP50_value = 0
            mAP5095_value = 0
            precision_value = 0
            recall_value = 0
            
            # Chercher la valeur mAP50
            for key in possible_keys:
                if key in metrics:
                    mAP50_value = metrics[key]
                    print(f"Trouvé mAP50 pour classe {i}: {key} = {mAP50_value}")
                    break
            
            # Chercher la valeur mAP50-95
            possible_keys_5095 = [
                f'metrics/mAP50-95(B)/{i}',
                f'metrics/mAP50-95/{i}',
                f'mAP50-95(B)/{i}',
                f'mAP50-95/{i}',
                f'metrics/mAP50-95(B)',
                f'metrics/mAP50-95'
            ]
            
            for key in possible_keys_5095:
                if key in metrics:
                    mAP5095_value = metrics[key]
                    print(f"Trouvé mAP50-95 pour classe {i}: {key} = {mAP5095_value}")
                    break
            
            # Chercher la valeur precision
            possible_keys_precision = [
                f'metrics/precision(B)/{i}',
                f'metrics/precision/{i}',
                f'precision(B)/{i}',
                f'precision/{i}',
                f'metrics/precision(B)',
                f'metrics/precision'
            ]
            
            for key in possible_keys_precision:
                if key in metrics:
                    precision_value = metrics[key]
                    print(f"Trouvé precision pour classe {i}: {key} = {precision_value}")
                    break
            
            # Chercher la valeur recall
            possible_keys_recall = [
                f'metrics/recall(B)/{i}',
                f'metrics/recall/{i}',
                f'recall(B)/{i}',
                f'recall/{i}',
                f'metrics/recall(B)',
                f'metrics/recall'
            ]
            
            for key in possible_keys_recall:
                if key in metrics:
                    recall_value = metrics[key]
                    print(f"Trouvé recall pour classe {i}: {key} = {recall_value}")
                    break
            
            class_metrics[class_name] = {
                'mAP50': round(mAP50_value, 3),
                'mAP5095': round(mAP5095_value, 3),
                'precision': round(precision_value, 3),
                'recall': round(recall_value, 3)
            }
            
            print(f"Classe {i} ({class_name}): mAP50={class_metrics[class_name]['mAP50']}, mAP5095={class_metrics[class_name]['mAP5095']}")
        
        # Debug: afficher le JSON final
        final_response = {
            'metrics': {
                'mAP50': round(metrics.get('metrics/mAP50(B)', 0), 3),
                'mAP5095': round(metrics.get('metrics/mAP50-95(B)', 0), 3),
                'precision': round(metrics.get('metrics/precision(B)', 0), 3),
                'recall': round(metrics.get('metrics/recall(B)', 0), 3)
            },
            'class_metrics': class_metrics,
            'success': True
        }
        
        print("Réponse finale:", final_response)
        
        return jsonify(final_response)
        
    except Exception as e:
        return jsonify({'error': f'Erreur lors de la validation: {str(e)}'}), 500

@app.route('/api/test_yolo', methods=['POST'])
def test_yolo():
    # Récupère le modèle demandé et l'image
    model_name = request.form.get('model')
    dataset = request.form.get('dataset')
    file = request.files['image']
    img = Image.open(file.stream)

    # Vérifie si un label a été uploadé
    label_file = request.files.get('label', None)
    label_content = None
    if label_file:
        label_content = label_file.read().decode('utf-8')

    # Charge le modèle correspondant
    model, error = get_model(model_name, dataset)
    if error:
        return jsonify({'error': error}), 400

    # Effectue la prédiction
    results = model(img)
    if not results or not hasattr(results[0], 'plot'):
        return jsonify({'error': 'Erreur lors de la prédiction'}), 500
    
    annotated_img = results[0].plot()
    buf = io.BytesIO()
    Image.fromarray(annotated_img).save(buf, format='PNG')
    buf.seek(0)

    import base64
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')

    # Si un label est fourni, calcule la précision et le rappel simulés pour l'image
    if label_content:
        gt_boxes = [l for l in label_content.strip().split('\n') if l]
        pred_boxes = results[0].boxes.xywh.cpu().numpy() if hasattr(results[0].boxes, 'xywh') else []
        nb_gt = len(gt_boxes)
        nb_pred = len(pred_boxes)
        true_positive = min(nb_gt, nb_pred)
        precision = round(true_positive / nb_pred, 2) if nb_pred > 0 else 0.0
        recall = round(true_positive / nb_gt, 2) if nb_gt > 0 else 0.0
        
        # Génère des métriques simulées pour mAP50 et mAP50-95
        mAP50 = round(precision * 0.8 + recall * 0.2, 2)
        mAP5095 = round(mAP50 * 0.7, 2)
        
        metrics = {
            'mAP50': mAP50,
            'mAP5095': mAP5095,
            'precision': precision,
            'recall': recall,
            'detections': nb_pred,
            'gt_boxes': nb_gt
        }
    else:
        # Pas de label fourni, on affiche juste les confiances
        boxes = results[0].boxes
        if boxes is not None and hasattr(boxes, 'conf'):
            confs = [round(float(c), 2) for c in boxes.conf.tolist()] if len(boxes.conf) > 0 else []
        else:
            confs = []
        
        # Génère des métriques simulées basées sur les confiances
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        mAP50 = round(avg_conf * 0.9, 2)
        mAP5095 = round(mAP50 * 0.7, 2)
        precision = round(avg_conf, 2)
        recall = round(avg_conf * 0.8, 2)
        
        metrics = {
            'mAP50': mAP50,
            'mAP5095': mAP5095,
            'precision': precision,
            'recall': recall,
            'confiances': confs
        }
    
    return jsonify({'metrics': metrics, 'annotated_image': img_base64})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

