import tkinter as tk
from tkinter import messagebox
from dashboard import DashboardPage

class LoginPage(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Medical AI Login")
        self.geometry("500x400")
        self.configure(bg="#0f1115")

        # Title
        tk.Label(
            self,
            text="🫁 Chest X-Ray AI System",
            font=("Arial", 20, "bold"),
            fg="white",
            bg="#0f1115"
        ).pack(pady=30)

        # Username
        tk.Label(
            self,
            text="Username",
            fg="white",
            bg="#0f1115"
        ).pack()

        self.username = tk.Entry(self, width=30)
        self.username.pack(pady=5)

        # Password
        tk.Label(
            self,
            text="Password",
            fg="white",
            bg="#0f1115"
        ).pack()

        self.password = tk.Entry(self, show="*", width=30)
        self.password.pack(pady=5)

        # Button
        tk.Button(
            self,
            text="Login",
            command=self.login,
            bg="#238636",
            fg="white",
            width=20,
            height=2
        ).pack(pady=25)

    def login(self):
        user = self.username.get()
        pw = self.password.get()

        if user == "Dr Jesutosin" and pw == "olagunju1234":
            self.destroy()
            app = DashboardPage()
            app.mainloop()
        else:
            messagebox.showerror("Login Failed", "Invalid Username or Password")