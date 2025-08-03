import os
import time
import tkinter as tk
from tkinter import scrolledtext
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def get_feat(f):
    feats, tags = [], []
    for l in os.listdir(f):     
        path = os.path.join(f, l)   
        if not os.path.isdir(path):
            continue
        for img_f in os.listdir(path):
            full_path = os.path.join(path, img_f)
            try:
                img = imread(full_path)
                img = resize(img, (128, 64))
                if img.ndim == 2:
                    img = np.stack([img]*3, axis=-1)
                feature = hog(
                    img, 
                    orientations=9, 
                    pixels_per_cell=(8, 8), 
                    cells_per_block=(2, 2), 
                    channel_axis=-1
                )
                feats.append(feature)
                tags.append(l)
            except Exception:
                continue
    return np.array(feats), np.array(tags)

def eval_model(clf, X_tr, y_tr, X_te, y_te):
    start_time = time.time()
    clf.fit(X_tr, y_tr)
    train_acc = accuracy_score(y_tr, clf.predict(X_tr)) * 100
    test_acc = accuracy_score(y_te, clf.predict(X_te)) * 100
    return train_acc, test_acc, time.time() - start_time
def start_process():
    out_box.delete(1.0, tk.END)
    train_dir = "C:\\Users\\user\\Desktop\\Assignment dataset\\train"
    test_dir = "C:\\Users\\user\\Desktop\\Assignment dataset\\test"
    # Data loading
    msg = "Loading data...\n"
    out_box.insert(tk.END, msg)
    print(msg.strip())
    X_tr, y_tr = get_feat(train_dir)
    X_te, y_te = get_feat(test_dir)
    encoder = LabelEncoder()
    y_tr_enc = encoder.fit_transform(y_tr)
    y_te_enc = encoder.transform(y_te)
    kernels = ['linear', 'poly', 'rbf', 'sigmoid']
    gammas = ['scale', 'auto', 0.001, 0.01, 0.1]
    best_score, model_info = 0, []
    header = "\nKernel\tGamma\tTrain %\tTest %\tTime\n" + "-"*60 + "\n"
    out_box.insert(tk.END, header)
    print(header.strip())

    for ker in kernels:
        for gm in gammas:
            if ker == 'linear' and gm != 'scale':  
                continue
            
            clf = SVC(kernel=ker, gamma=gm if ker != 'linear' else 'scale')
            gm_disp = "N/A" if ker == 'linear' else str(gm)
            
            train_acc, test_acc, duration = eval_model(
                clf, X_tr, y_tr_enc, X_te, y_te_enc
            )
            
            model_info.append((f"{ker}_{gm_disp}", test_acc))
            if test_acc > best_score:
                best_score, best_model = test_acc, clf
                best_params = f"{ker} (gamma: {gm_disp})"

            line = f"{ker:<7}\t{gm_disp:<7}\t{train_acc:.2f}%\t{test_acc:.2f}%\t{duration:.2f}s\n"
            out_box.insert(tk.END, line)
            print(line.strip())

    result_msg = f"\nTop Result: {best_params}, Accuracy={best_score:.2f}%\n"
    out_box.insert(tk.END, result_msg)
    print(result_msg.strip())
    
    plots(best_model, X_te, y_te_enc, encoder, model_info)

def plots(model, X_test, y_test, encoder, model_info):
    preds = model.predict(X_test)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap='cool', display_labels=encoder.classes_)
    plt.title("Confusion Matrix")
    plt.show()
    report = classification_report(y_test, preds, target_names=encoder.classes_, output_dict=True)
    sns.heatmap(pd.DataFrame(report).iloc[:-1, :-1], annot=True, cmap="crest")
    plt.title("Classification Report")
    plt.show()
    labels, scores = zip(*model_info)
    sns.barplot(x=list(labels), y=list(scores))
    plt.xticks(rotation=45)
    plt.ylabel("Test Accuracy")
    plt.title("Kernel-Gamma Comparison")
    plt.tight_layout()
    plt.show()

#tk shakl
app = tk.Tk()
app.title("Image Classifier")
app.geometry("700x500")

tk.Button(
    app, 
    text="Run", 
    command=start_process, 
    bg="#8ecae6", 
    font=("Helvetica", 13)
).pack(pady=8)

out_box = scrolledtext.ScrolledText(app, width=80, height=25, font=("Consolas", 9))
out_box.pack(padx=10, pady=10)
app.mainloop()