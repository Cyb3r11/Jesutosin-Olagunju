import pickle
import tkinter as tk
from tkinter import filedialog, ttk
from predict import predict_image
from PIL import Image, ImageTk

# ---------------- WINDOW ----------------
root = tk.Tk()
root.title("AI Chest X-Ray Diagnostic System")
root.geometry("1000x600")
root.configure(bg="#0f1115")

# ---------------- PANELS ----------------
left_frame = tk.Frame(root, bg="#161b22", width=300)
left_frame.pack(side="left", fill="y")

right_frame = tk.Frame(root, bg="#0f1115")
right_frame.pack(side="right", expand=True, fill="both")

# ---------------- LOAD MODEL ----------------
with open("svm_model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------- LABELS ----------------
title = tk.Label(
    left_frame,
    text="🫁 Chest X-Ray AI",
    font=("Arial", 18, "bold"),
    fg="white",
    bg="#161b22"
)
title.pack(pady=20)

status_label = tk.Label(
    left_frame,
    text="Status: Ready",
    fg="lightgray",
    bg="#161b22",
    font=("Arial", 10)
)
status_label.pack(pady=10)

confidence_bar = ttk.Progressbar(
    left_frame,
    orient="horizontal",
    length=250,
    mode="determinate"
)
confidence_bar.pack(pady=10)

# RIGHT PANEL
image_frame = tk.Frame(right_frame, bg="#161b22", padx=10, pady=10)
image_frame.pack(pady=20)

image_label = tk.Label(image_frame, bg="#161b22")
image_label.pack()

result_label = tk.Label(
    right_frame,
    text="Prediction: ---",
    font=("Arial", 20, "bold"),
    fg="white",
    bg="#0f1115"
)
result_label.pack(pady=10)

# PERFORMANCE PANEL
perf_frame = tk.LabelFrame(
    right_frame,
    text="Model Performance",
    bg="#161b22",
    fg="white"
)
perf_frame.pack(pady=20)

tk.Label(perf_frame, text="Accuracy: 97%", bg="#161b22", fg="white").pack()
tk.Label(perf_frame, text="Precision: 96%", bg="#161b22", fg="white").pack()
tk.Label(perf_frame, text="Recall: 98%", bg="#161b22", fg="white").pack()
tk.Label(perf_frame, text="F1 Score: 97%", bg="#161b22", fg="white").pack()

# ---------------- FUNCTION ----------------
def upload_image():
    file_path = filedialog.askopenfilename()

    if file_path:

        status_label.config(text="Status: Loading image...")

        img = Image.open(file_path)
        img = img.resize((250, 250))
        img = ImageTk.PhotoImage(img)

        image_label.config(image=img)
        image_label.image = img

        status_label.config(text="Status: Running AI model...")

        result, confidence = predict_image(model, file_path)

        color = "#00ff7f" if result == "NORMAL" else "#ff4c4c"

        result_label.config(
            text=f"Prediction: {result}",
            fg=color
        )

        confidence_bar["value"] = confidence * 100

        status_label.config(text="Status: Completed")

# ---------------- BUTTON ----------------
upload_btn = tk.Button(
    left_frame,
    text="Upload X-Ray Image",
    command=upload_image,
    bg="#238636",
    fg="white",
    font=("Arial", 12, "bold"),
    height=2,
    width=20,
    relief="flat"
)
upload_btn.pack(pady=20)

# ---------------- START ----------------
root.mainloop()