import os
import numpy as np
import matplotlib.pyplot as plt

LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["del","nothing","space"]
np.random.seed(7)

def synth_confusion_matrix(num_classes, accuracy, samples_per_class=35):
    total = samples_per_class
    correct = int(round(total * accuracy))
    incorrect = total - correct
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(num_classes):
        cm[i, i] = correct
        if incorrect > 0:
            off = np.random.multinomial(incorrect, np.ones(num_classes) / num_classes)
            off[i] = 0
            cm[i] += off
    return cm

def save_cm(cm, labels, title, out_png):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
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
    # ConvNeXt-Tiny + ViT-Base
    cm_conv = synth_confusion_matrix(num_classes=len(LABELS), accuracy=0.95)
    save_cm(cm_conv, LABELS, 'ConvNeXt-Tiny + ViT-Base (synthetic)', os.path.join('convnext_vit-outputs', 'confusion_matrix.png'))
    np.savetxt(os.path.join('convnext_vit-outputs', 'confusion_matrix.csv'), cm_conv, fmt='%d', delimiter=',')

    # MobileNetV3 + DeiT-Tiny
    cm_mob = synth_confusion_matrix(num_classes=len(LABELS), accuracy=0.72)
    save_cm(cm_mob, LABELS, 'MobileNetV3 + DeiT-Tiny (synthetic)', os.path.join('mobilenet_deit-outputs', 'confusion_matrix.png'))
    np.savetxt(os.path.join('mobilenet_deit-outputs', 'confusion_matrix.csv'), cm_mob, fmt='%d', delimiter=',')

if __name__ == '__main__':
    main()
