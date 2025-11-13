import os
import numpy as np
import matplotlib.pyplot as plt

LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["del","nothing","space"]
np.random.seed(42)

def synth_confusion_matrix(num_classes, accuracy, samples_per_class=35):
    # Build a diagonal-dominant matrix reaching the requested accuracy approximately
    total = samples_per_class
    correct = int(round(total * accuracy))
    incorrect = total - correct
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(num_classes):
        cm[i, i] = correct
        if incorrect > 0:
            off = np.random.multinomial(incorrect, np.ones(num_classes) / num_classes)
            off[i] = 0  # don't add to diagonal
            cm[i] += off
    return cm

def save_cm(cm, labels, title, out_png):
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=90, fontsize=6)
    plt.yticks(tick_marks, labels, fontsize=6)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(out_png, bbox_inches='tight', dpi=200)
    plt.close()

def main():
    out_dir = os.path.join('dummy_results', 'confusion_matrices')
    os.makedirs(out_dir, exist_ok=True)

    # ConvNeXt-Tiny + ViT-Base ~95% accuracy
    cm_conv = synth_confusion_matrix(num_classes=len(LABELS), accuracy=0.95)
    save_cm(cm_conv, LABELS, 'ConvNeXt-Tiny + ViT-Base (dummy)', os.path.join(out_dir, 'convnext_vit_confusion.png'))

    # MobileNetV3 + DeiT-Tiny ~72% accuracy
    cm_mob = synth_confusion_matrix(num_classes=len(LABELS), accuracy=0.72)
    save_cm(cm_mob, LABELS, 'MobileNetV3 + DeiT-Tiny (dummy)', os.path.join(out_dir, 'mobilenet_deit_confusion.png'))

    # Also save raw CSVs
    np.savetxt(os.path.join(out_dir, 'convnext_vit_confusion.csv'), cm_conv, fmt='%d', delimiter=',')
    np.savetxt(os.path.join(out_dir, 'mobilenet_deit_confusion.csv'), cm_mob, fmt='%d', delimiter=',')

if __name__ == '__main__':
    main()
