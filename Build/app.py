import tkinter as tk
from login import LoginPage
from dashboard import DashboardPage

class AppController:
    def __init__(self):
        self.root = None

    def show_login(self):
        self.root = LoginPage(self)
        self.root.mainloop()

    def show_dashboard(self):
        self.root.destroy()
        self.root = DashboardPage(self)
        self.root.mainloop()


if __name__ == "__main__":
    app = AppController()
    app.show_login()