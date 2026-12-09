import tkinter as tk
from tkinter import ttk, filedialog
import pickle
from PIL import Image, ImageTk
from predict import predict_image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from reportlab.pdfgen import canvas
from datetime import datetime

class DashboardPage(tk.Tk):
    def __init__(self):
        super().__init__()

        # Load model
        with open("svm_model.pkl", "rb") as f:
            self.model = pickle.load(f)
            
        style = ttk.Style()
        style.theme_use("clam")    

        self.history_data = []
        self.current_patient = {}
        
        style.configure(
        "Treeview",
        background="#161b22",
        foreground="white",
        fieldbackground="#161b22",
        rowheight=30,
        bordercolor="#0f1115",
        borderwidth=0
)

        style.configure(
        "Treeview.Heading",
        background="#0f1115",
        foreground="white",
        relief="flat"
)

        style.map(
        "Treeview",
        background=[("selected", "#238636")],
        foreground=[("selected", "white")]
)

        # Window
        self.title("Medical AI Dashboard")
        self.geometry("1100x650")
        self.configure(bg="#0f1115")

        # Sidebar
        self.sidebar = tk.Frame(self, bg="#161b22", width=260)
        self.sidebar.pack(side="left", fill="y")

        # Content
        self.content = tk.Frame(self, bg="#0f1115")
        self.content.pack(side="right", expand=True, fill="both")

        tk.Label(
            self.sidebar,
            text="🫁 AI Dashboard",
            font=("Arial", 18, "bold"),
            fg="white",
            bg="#161b22"
        ).pack(pady=20)

        self.menu_button("Home", self.show_home)
        self.menu_button("Patient Entry", self.show_patient)
        self.menu_button("Prediction", self.show_prediction)
        self.menu_button("Graphs", self.show_graphs)
        self.menu_button("History", self.show_history)
        self.menu_button("Logout", self.destroy)

        self.show_home()
        
    #-----------------------------
    def update_clock(self):
        from datetime import datetime

        now = datetime.now().strftime("%d %b %Y   %H:%M:%S")
        self.time_label.config(text=now)

        self.after(1000, self.update_clock)

    #-----------------------------
    def make_card(self, parent, title, value):
        card = tk.Frame(parent, bg="#161b22", padx=25, pady=20)
        card.pack(side="left", padx=12)

        tk.Label(
        card,
        text=title,
        fg="lightgray",
        bg="#161b22"
        ).pack()

        tk.Label(
        card,
        text=value,
        fg="white",
        bg="#161b22",
        font=("Arial", 22, "bold")
        ).pack()    

    # ----------------------------
    def menu_button(self, text, command):
        tk.Button(
            self.sidebar,
            text=text,
            command=command,
            width=22,
            height=2,
            bg="#238636",
            fg="white",
            relief="flat",
            font=("Arial", 10, "bold")
        ).pack(pady=6)

    def clear_content(self):
        for widget in self.content.winfo_children():
            widget.destroy()

    # ----------------------------
    def show_home(self):
        self.clear_content()

        tk.Label(
        self.content,
        text="Welcome to Chest X-Ray AI System",
        font=("Arial", 26, "bold"),
        fg="white",
        bg="#0f1115"
        ).pack(pady=25)

        self.time_label = tk.Label(
        self.content,
        font=("Arial", 18),
        fg="#00ff7f",
        bg="#0f1115"
        )
        self.time_label.pack(pady=10)

        self.update_clock()

        # Cards
        cards = tk.Frame(self.content, bg="#0f1115")
        cards.pack(pady=30)

        self.make_card(cards, "Patients Today", "24")
        self.make_card(cards, "Predictions", "18")
        self.make_card(cards, "Accuracy", "95%")

    # ----------------------------
    def show_patient(self):
        self.clear_content()

        tk.Label(
        self.content,
        text="Patient Registration",
        font=("Arial", 24, "bold"),
        fg="white",
        bg="#0f1115"
        ).pack(pady=20)

        form = tk.Frame(self.content, bg="#161b22", padx=20, pady=20)
        form.pack(pady=10)

        tk.Label(form, text="Full Name", fg="white", bg="#161b22").grid(row=0, column=0, pady=8, sticky="w")
        self.name_entry = tk.Entry(form, width=30)
        self.name_entry.grid(row=0, column=1)

        tk.Label(form, text="Age", fg="white", bg="#161b22").grid(row=1, column=0, pady=8, sticky="w")
        self.age_entry = tk.Entry(form, width=30)
        self.age_entry.grid(row=1, column=1)

        tk.Label(form, text="Gender", fg="white", bg="#161b22").grid(row=2, column=0, pady=8, sticky="w")
        self.gender_combo = ttk.Combobox(form, values=["Male", "Female"], width=27)
        self.gender_combo.grid(row=2, column=1)

        tk.Label(form, text="Patient ID", fg="white", bg="#161b22").grid(row=3, column=0, pady=8, sticky="w")
        self.id_entry = tk.Entry(form, width=30)
        self.id_entry.grid(row=3, column=1)

        tk.Button(
        self.content,
        text="Continue to Prediction",
        command=self.save_patient_info,
        bg="#238636",
        fg="white",
        width=25,
        height=2
        ).pack(pady=20)
        
    def save_patient_info(self):
        self.current_patient = {
        "name": self.name_entry.get(),
        "age": self.age_entry.get(),
        "gender": self.gender_combo.get(),
        "id": self.id_entry.get()
    }

        self.show_prediction()    

    # ----------------------------
    def show_prediction(self):
        self.clear_content()

        tk.Label(
        self.content,
        text="AI Prediction Page",
        font=("Arial", 22, "bold"),
        fg="white",
        bg="#0f1115"
        ).pack(pady=20)

        self.image_label = tk.Label(self.content, bg="#0f1115")
        self.image_label.pack(pady=15)

        self.result_label = tk.Label(
        self.content,
        text="Prediction: ---",
        font=("Arial", 18, "bold"),
        fg="white",
        bg="#0f1115"
        )
        self.result_label.pack(pady=10)

        self.conf_label = tk.Label(
        self.content,
        text="Confidence: ---",
        font=("Arial", 12),
        fg="lightgray",
        bg="#0f1115"
        )
        self.conf_label.pack(pady=5)

        self.progress = ttk.Progressbar(
        self.content,
        length=300,
        mode="determinate"
        )
        self.progress.pack(pady=10)

        tk.Button(
        self.content,
        text="Upload X-Ray Image",
        command=self.run_prediction,
        bg="#238636",
        fg="white",
        width=22,
        height=2
        ).pack(pady=20)
        
        tk.Button(
        self.content,
        text="Save Report PDF",
        command=self.save_pdf_report,
        bg="#1f6feb",
        fg="white",
        width=25,
        height=2
        ).pack(pady=10)

    # ----------------------------
    def run_prediction(self):
        file_path = filedialog.askopenfilename()

        if file_path:
            # preview image
            img = Image.open(file_path)
            img = img.resize((250, 250))
            img = ImageTk.PhotoImage(img)

            self.image_label.config(image=img)
            self.image_label.image = img

            # predict
            result, confidence = predict_image(self.model, file_path)

            color = "#00ff7f" if result == "NORMAL" else "#ff4c4c"

            self.result_label.config(
                text=f"Prediction: {result}",
                fg=color
            )

            percent = confidence

            self.conf_label.config(
                text=f"Confidence: {percent:.2f}%"
            )

            self.progress["value"] = percent

            patient_name = self.current_patient.get("name", "Unknown")
            patient_id = self.current_patient.get("id", "N/A")

            self.history_data.append(
            ("Today", f"{patient_name} ({patient_id})", result, f"{percent:.2f}%")
            )
            

    # ----------------------------
    def show_graphs(self):

        self.clear_content()

        title = tk.Label(
        self.content,
        text="AI Performance Analytics",
        font=("Arial", 24, "bold"),
        fg="white",
        bg="#0f1115"
    )

        title.pack(pady=15)

    # =========================
    # Create Figure
    # =========================

        fig = plt.Figure(figsize=(12, 5), dpi=100)

    # -------------------------
    # Chart 1: Metrics
    # -------------------------

        ax1 = fig.add_subplot(121)

        metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
        scores = [94, 93, 95, 94]

        ax1.bar(metrics, scores)

        ax1.set_ylim(0, 100)

        ax1.set_title("Model Performance Metrics")

        ax1.set_ylabel("Percentage")

    # -------------------------
    # Chart 2: Confusion Matrix
    # -------------------------

        ax2 = fig.add_subplot(122)

        cm = np.array([
        [120, 8],
        [6, 140]
        ])

        ax2.imshow(cm)

        ax2.set_title("Confusion Matrix")

        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])

        ax2.set_xticklabels(["NORMAL", "PNEUMONIA"])
        ax2.set_yticklabels(["NORMAL", "PNEUMONIA"])

        for i in range(2):
         for j in range(2):

            ax2.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="white",
                fontsize=12
            )

    # =========================
    # Add Graph To Tkinter
    # =========================

        canvas = FigureCanvasTkAgg(fig, master=self.content)

        canvas.draw()

        canvas.get_tk_widget().pack(
        fill="both",
        expand=True,
        padx=20,
        pady=20
    )

    #-----------------------------
    def save_pdf_report(self):
        patient_name = self.current_patient.get("name", "Unknown")
        patient_id = self.current_patient.get("id", "N/A")

        result = self.result_label.cget("text").replace("Prediction: ", "")
        confidence = self.conf_label.cget("text").replace("Confidence: ", "")

        file_name = f"{patient_name}_report.pdf"

        pdf = canvas.Canvas(file_name)
        pdf.setFont("Helvetica-Bold", 18)
        pdf.drawString(180, 800, "Medical AI Report")

        pdf.setFont("Helvetica", 12)
        pdf.drawString(50, 740, f"Patient Name: {patient_name}")
        pdf.drawString(50, 720, f"Patient ID: {patient_id}")
        pdf.drawString(50, 700, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

        pdf.drawString(50, 660, f"Prediction Result: {result}")
        pdf.drawString(50, 640, f"Confidence: {confidence}")

        pdf.drawString(50, 580, "Generated by Chest X-Ray AI Diagnostic System")

        pdf.save()

    # ----------------------------
    def show_history(self):
        self.clear_content()

        tk.Label(
        self.content,
        text="Patient Prediction History",
        font=("Arial", 24, "bold"),
        fg="white",
        bg="#0f1115"
        ).pack(pady=15)

        # Stats top row
        stats = tk.Frame(self.content, bg="#0f1115")
        stats.pack(pady=10)

        total = len(self.history_data)

        tk.Label(
        stats,
        text=f"Total Records: {total}",
        fg="#00ff7f",
        bg="#161b22",
        font=("Arial", 14, "bold"),
        padx=20,
        pady=10
        ).pack(side="left", padx=10)

        # Table frame
        table_frame = tk.Frame(self.content, bg="#0f1115")
        table_frame.pack(fill="both", expand=True, padx=20, pady=15)

        scrollbar = ttk.Scrollbar(table_frame)
        scrollbar.pack(side="right", fill="y")

        table = ttk.Treeview(
        table_frame,
        columns=("date", "patient", "result", "confidence"),
        show="headings",
        yscrollcommand=scrollbar.set
        )

        scrollbar.config(command=table.yview)

        table.heading("date", text="Date")
        table.heading("patient", text="Patient")
        table.heading("result", text="Result")
        table.heading("confidence", text="Confidence")

        table.column("date", width=140, anchor="center")
        table.column("patient", width=250)
        table.column("result", width=150, anchor="center")
        table.column("confidence", width=120, anchor="center")

        table.pack(fill="both", expand=True)

        # Insert rows
        for row in self.history_data:
         tag = "normal" if row[2] == "NORMAL" else "danger"
        table.insert("", "end", values=row, tags=(tag,))

        table.tag_configure("normal", foreground="#00ff7f")
        table.tag_configure("danger", foreground="#ff4c4c")
        for row in self.history_data:
         tag = "normal" if row[2] == "NORMAL" else "danger"
         table.insert("", "end", values=row, tags=(tag,))