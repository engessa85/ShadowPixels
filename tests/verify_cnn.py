"""Compare the app's saved CNN inference with the original reserved test run."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from core.cnn_detection import MODEL, load_model, predict
from core.evidence_manager import new_experiment
from core.steganography import load_rgb


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('Cover', 'Stego')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification_metrics(rows):
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        actual = CLASSES.index(row['dataset_class'])
        predicted = CLASSES.index(row['current_prediction'])
        matrix[actual][predicted] += 1
    (tn, fp), (fn, tp) = matrix
    return {
        'accuracy': (tn + tp) / len(rows),
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall': tp / (tp + fn) if tp + fn else 0.0,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        'confusion_matrix': matrix,
    }


def main():
    archive = ROOT / 'evidence' / 'cnn'
    test_dir = ROOT / 'evidence' / 'dataset_100' / 'test'
    historical = json.loads((archive / 'test_metrics.json').read_text(encoding='utf-8'))
    with (archive / 'test_predictions.csv').open(newline='', encoding='utf-8') as file:
        original = {(row['filename'], int(row['actual'])): row for row in csv.DictReader(file)}
    cases = [(path, label) for label, name in enumerate(CLASSES)
             for path in sorted((test_dir / name.lower()).glob('*.png'))]
    if len(cases) != 30 or {(path.name, label) for path, label in cases} != original.keys():
        raise ValueError('Test files and saved prediction rows do not match one-to-one.')

    digest = file_hash(MODEL)
    if MODEL.name != historical['model'] or digest != file_hash(archive / MODEL.name):
        raise ValueError('Application checkpoint differs from the archived checkpoint.')
    cnn = load_model()
    first_layer = cnn.layers[0]
    kernel = first_layer.get_weights()[0]
    if (cnn.input_shape != (None, 256, 256, 3) or cnn.output_shape != (None, 1)
            or cnn.layers[-1].activation.__name__ != 'sigmoid'
            or first_layer.name != 'blue_high_pass' or first_layer.trainable
            or np.any(kernel[:, :, :2, :]) or not np.any(kernel[:, :, 2, :])
            or any(isinstance(layer, tf.keras.layers.Rescaling) for layer in cnn.layers)):
        raise ValueError('Checkpoint does not have the original RGB residual CNN structure.')

    rows = []
    score_drifts = []
    minimum, maximum = 255, 0
    threshold = historical['threshold']
    for path, actual in cases:
        pixels = load_rgb(path)
        notebook_rgb = tf.io.decode_png(tf.io.read_file(str(path)), channels=3).numpy()
        if pixels.shape != (256, 256, 3) or pixels.dtype != np.uint8 or not np.array_equal(pixels, notebook_rgb):
            raise ValueError(f'App and notebook RGB inputs differ for {path}.')
        minimum = min(minimum, int(pixels.min()))
        maximum = max(maximum, int(pixels.max()))
        result = predict(cnn, pixels)
        score = result['stego_score']
        if result['predicted'] != int(score >= threshold):
            raise ValueError(f'App and notebook threshold rules differ for {path}.')
        prior = original[path.name, actual]
        original_score = float(prior['stego_score']) if prior.get('stego_score') else None
        if original_score is not None:
            score_drifts.append(abs(score - original_score))
        rows.append({
            'image_id': path.name,
            'dataset_class': CLASSES[actual],
            'original_prediction': CLASSES[int(prior['predicted'])],
            'current_prediction': result['label'],
            'original_stego_score': original_score,
            'current_stego_score': score,
            'current_cover_score': result['cover_score'],
            'prediction_matches': result['predicted'] == int(prior['predicted']),
            'classification': 'Correct' if result['predicted'] == actual else 'Incorrect',
        })

    settings = {
        'model': MODEL.name, 'checkpoint_sha256': digest, 'tensorflow': tf.__version__,
        'threshold': threshold, 'class_mapping': {'0': 'Cover', '1': 'Stego'},
        'input_shape': [256, 256, 3], 'inference_dtype': 'float32',
        'observed_pixel_range': [minimum, maximum], 'notebook_rgb_inputs_matched': len(rows),
        'model_preprocessing': 'Fixed blue-channel high-pass convolution and tanh',
        'external_normalization': False, 'training': False,
    }
    summary = {
        **settings,
        'test_images': len(rows),
        'prediction_matches': sum(row['prediction_matches'] for row in rows),
        'max_absolute_stego_score_difference': max(score_drifts, default=None),
        'matrix_axes': {'rows': list(CLASSES), 'columns': list(CLASSES)},
        'original_metrics': {key: historical[key] for key in classification_metrics(rows)},
        'current_metrics': classification_metrics(rows),
    }
    output = new_experiment(ROOT / 'experiments', 'cnn_integration_regression', settings)
    with (output / 'cnn_regression_predictions.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'cnn_regression_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(output)
    print(json.dumps(summary, indent=2))
    for row in rows:
        if row['image_id'] in ('0818.png', '0829.png'):
            print(row)


if __name__ == '__main__':
    main()
