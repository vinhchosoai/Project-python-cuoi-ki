import os
import io
import json
import sqlite3
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import pyarrow  # noqa: F401

    PARQUET_ENGINE = "pyarrow"
except ImportError:
    try:
        import fastparquet  # noqa: F401

        PARQUET_ENGINE = "fastparquet"
    except ImportError:
        PARQUET_ENGINE = None


class App(tk.Tk):
    # Initializes the UI
    def __init__(self):
        super().__init__()
        self.title("Data SQL Plot & Predict")
        self.geometry("1200x720")
        self.conn = None
        self.db_path = None
        self.current_df = None
        self.last_sql_df = None
        self.clf = None
        self._build_ui()

    # Builds the UI layout
    def _build_ui(self):
        control = ttk.Frame(self)
        control.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)

        io_box = ttk.LabelFrame(control, text="I/O")
        io_box.pack(fill=tk.X, pady=4)

        btn_gen = ttk.Button(io_box, text="Tạo dữ liệu", command=self.generate_data)
        btn_gen.pack(fill=tk.X, padx=4, pady=2)

        ttk.Label(io_box, text="URL").pack(anchor=tk.W, padx=4)
        self.url_var = tk.StringVar()
        url_entry = ttk.Entry(io_box, textvariable=self.url_var)
        url_entry.pack(fill=tk.X, padx=4)
        btn_url = ttk.Button(io_box, text="Tải dữ liệu từ URL", command=self.load_from_url)
        btn_url.pack(fill=tk.X, padx=4, pady=2)

        db_box = ttk.LabelFrame(control, text="SQLite")
        db_box.pack(fill=tk.X, pady=6)
        btn_db = ttk.Button(db_box, text="Chọn… (tạo DB & Huấn luyện)", command=self.choose_file_create_db)
        btn_db.pack(fill=tk.X, padx=4, pady=2)
        self.db_label = ttk.Label(db_box, text="DB: <chưa chọn>")
        self.db_label.pack(fill=tk.X, padx=4, pady=2)

        sql_box = ttk.LabelFrame(control, text="SQL")
        sql_box.pack(fill=tk.BOTH, expand=True, pady=6)
        self.sql_text = tk.Text(sql_box, height=10)
        self.sql_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        btn_run = ttk.Button(sql_box, text="Chạy SQL & vẽ", command=self.run_sql_and_plot)
        btn_run.pack(fill=tk.X, padx=4, pady=2)
        btn_export = ttk.Button(sql_box, text="Xuất kết quả SQL", command=self.export_sql)
        btn_export.pack(fill=tk.X, padx=4, pady=2)

        pred_box = ttk.LabelFrame(control, text="Dự đoán giá tuần")
        pred_box.pack(fill=tk.X, pady=6)
        self.prod_var = tk.StringVar()
        ttk.Entry(pred_box, textvariable=self.prod_var).pack(fill=tk.X, padx=4, pady=2)
        ttk.Button(pred_box, text="Tiên đoán", command=self.predict_price).pack(fill=tk.X, padx=4, pady=2)

        convert_box = ttk.LabelFrame(control, text="Chuyển đổi")
        convert_box.pack(fill=tk.X, pady=6)
        ttk.Button(convert_box, text="Parquet → CSV", command=self.convert_parquet_to_csv).pack(fill=tk.X, padx=4,
                                                                                                pady=2)
        ttk.Button(convert_box, text="Parquet URL → CSV", command=self.parquet_url_to_csv).pack(fill=tk.X, padx=4,
                                                                                                pady=2)

        plot_box = ttk.LabelFrame(self, text="Biểu đồ")
        plot_box.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.fig = Figure(figsize=(6, 4))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_box)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        ttk.Button(plot_box, text="Lưu biểu đồ", command=self.save_plot).pack(fill=tk.X, padx=6, pady=4)

        table_box = ttk.LabelFrame(self, text="Bảng dữ liệu")
        table_box.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.tree = ttk.Treeview(table_box, show='headings')
        self.tree.pack(fill=tk.BOTH, expand=True)
        yscroll = ttk.Scrollbar(table_box, orient=tk.VERTICAL, command=self.tree.yview)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=yscroll.set)

    # Generates sample data
    def generate_data(self):
        rng = np.random.default_rng(42)
        n = 300
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        products = rng.choice(["Phone X", "Phone X Pro", "Laptop Air", "Laptop Pro", "Headphone Max", "Watch S"],
                              size=n)
        base_price = {"Phone X": 500, "Phone X Pro": 700, "Laptop Air": 900, "Laptop Pro": 1400, "Headphone Max": 300,
                      "Watch S": 250}
        price = np.array([base_price[p] for p in products], dtype=float) + rng.normal(0, 30, n) + np.linspace(-20, 20,
                                                                                                              n)
        price = np.clip(price, 50, None)
        df = pd.DataFrame({
            "id": np.arange(1, n + 1), "date": dates, "product": products,
            "price": price.round(2), "week": pd.to_datetime(dates).to_period('W').astype(str),
            "x": rng.normal(0, 1, size=n).round(4),
            "y": (2 * rng.normal(0, 1, size=n) + rng.normal(0, 0.5, n)).round(4),
            "up_next": np.where(np.sign(np.r_[np.diff(price), 0]) > 0, 1, 0)
        })
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        df.to_csv(f"generated_{ts}.csv", index=False)
        df.to_json(f"generated_{ts}.json", orient="records", date_format="iso")
        self.current_df = df
        self._show_df(df.head(50))
        messagebox.showinfo("OK", "Đã tạo file CSV và JSON.")
        self._train_model(df)

    # Loads data from a URL
    def load_from_url(self):
        url = self.url_var.get().strip()
        if not url:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập URL.")
            return
        try:
            url = self._canonicalize_url(url)
            r = requests.get(url, timeout=60, allow_redirects=True)
            r.raise_for_status()
            bio = io.BytesIO(r.content)
            df = None
            try:
                df = pd.read_csv(bio)
            except Exception:
                try:
                    bio.seek(0); df = pd.read_json(bio, lines=True)
                except Exception:
                    if PARQUET_ENGINE:
                        try:
                            bio.seek(0)
                            if not self._looks_like_parquet(bio): raise ValueError("URL is not a direct Parquet file.")
                            bio.seek(0);
                            df = pd.read_parquet(bio, engine=PARQUET_ENGINE)
                        except Exception:
                            pass
            if df is None: raise ValueError("Không thể đọc dữ liệu từ URL.")
            self.current_df = df
            self._show_df(df.head(100))
            messagebox.showinfo("OK", "Đã tải và hiển thị dữ liệu.")
            self._train_model(df)
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # Opens a file and creates/connects to a database
    def choose_file_create_db(self):
        path = filedialog.askopenfilename(filetypes=[("All Data", "*.csv *.json *.parquet *.db"), ("Database", "*.db")])
        if not path: return
        try:
            if path.lower().endswith(".db"):
                save_db = path
                conn = sqlite3.connect(save_db)
                df = pd.read_sql_query("SELECT * FROM data", conn)
            else:
                if path.lower().endswith(".csv"):
                    df = pd.read_csv(path)
                elif path.lower().endswith(".json"):
                    try:
                        df = pd.read_json(path, lines=True)
                    except Exception:
                        df = pd.read_json(path)
                else:
                    if not PARQUET_ENGINE: raise ImportError("Cần cài pyarrow/fastparquet.")
                    df = pd.read_parquet(path, engine=PARQUET_ENGINE)
                save_db = filedialog.asksaveasfilename(defaultextension=".db", filetypes=[("SQLite DB", "*.db")])
                if not save_db: return
                conn = sqlite3.connect(save_db)
                df.to_sql("data", conn, if_exists="replace", index=False)
                conn.commit()

            self._set_conn(conn, save_db)
            self.current_df = df
            self._show_df(df.head(50))
            messagebox.showinfo("OK", f"Đã kết nối DB: {os.path.basename(save_db)}")
            self._train_model(df)
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # Runs SQL query and plots the result
    def run_sql_and_plot(self):
        try:
            sql = self.sql_text.get("1.0", tk.END).strip()
            if sql:
                if not self.conn: raise ValueError("Chưa kết nối database.")
                df = pd.read_sql_query(sql, self.conn)
            else:
                if self.current_df is not None:
                    df = self._default_xy(self.current_df)
                elif self.conn:
                    cols = self._table_columns()
                    if not cols: raise ValueError("Bảng không có cột.")
                    num_cols = self._numeric_columns_from_db(cols)
                    sql = f'SELECT "{num_cols[0]}", "{num_cols[1]}" FROM data' if len(
                        num_cols) >= 2 else f'SELECT "{cols[0]}" FROM data'
                    df = pd.read_sql_query(sql, self.conn)
                else:
                    raise ValueError("Không có dữ liệu để vẽ.")
            self.last_sql_df, self.current_df = df, df
            self._show_df(df)
            self._plot_df(df)
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # Saves the plot to a file
    def save_plot(self):
        if not self.ax.has_data():
            messagebox.showwarning("Cảnh báo", "Không có gì để lưu.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            try:
                self.fig.savefig(path, bbox_inches="tight", dpi=150)
                messagebox.showinfo("OK", f"Đã lưu biểu đồ: {path}")
            except Exception as e:
                messagebox.showerror("Lỗi", str(e))

    # Predicts price trend based on text input
    def predict_price(self):
        text = self.prod_var.get().strip()
        if not text:
            messagebox.showwarning("Cảnh báo", "Nhập thông tin sản phẩm.")
            return
        if self.clf is None:
            messagebox.showwarning("Cảnh báo", "Mô hình chưa được huấn luyện. Vui lòng tải dữ liệu trước.")
            return
        try:
            prob = self.clf.predict_proba([text])[0][1]
            messagebox.showinfo("Tiên đoán", f"{'Tăng' if prob >= 0.5 else 'Giảm'} (p={prob:.2f})")
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # Exports SQL results to a file
    def export_sql(self):
        if self.last_sql_df is None:
            messagebox.showwarning("Cảnh báo", "Chưa có kết quả SQL để xuất.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx")])
        if not path: return
        try:
            if path.lower().endswith(".xlsx"):
                self.last_sql_df.to_excel(path, index=False)
            else:
                self.last_sql_df.to_csv(path, index=False)
            messagebox.showinfo("OK", f"Đã xuất file: {path}")
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # Converts a local Parquet file to CSV
    def convert_parquet_to_csv(self):
        path = filedialog.askopenfilename(filetypes=[("Parquet", "*.parquet")])
        if not path: return
        try:
            if not PARQUET_ENGINE: raise ImportError("Cần cài pyarrow/fastparquet.")
            df = pd.read_parquet(path, engine=PARQUET_ENGINE)
            save_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if save_path:
                df.to_csv(save_path, index=False)
                messagebox.showinfo("OK", f"Đã chuyển đổi và lưu tại: {save_path}")
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # Converts a Parquet file from a URL to CSV
    def parquet_url_to_csv(self):
        url = self.url_var.get().strip()
        if not url:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập URL vào ô bên trên.")
            return
        if not PARQUET_ENGINE:
            messagebox.showerror("Lỗi", "Cần cài pyarrow/fastparquet.")
            return
        try:
            url = self._canonicalize_url(url)
            r = requests.get(url, timeout=60, allow_redirects=True)
            r.raise_for_status()
            bio = io.BytesIO(r.content)
            if not self._looks_like_parquet(bio): raise ValueError("URL không trỏ đến file Parquet.")
            bio.seek(0)
            df = pd.read_parquet(bio, engine=PARQUET_ENGINE)
            save_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if save_path:
                df.to_csv(save_path, index=False)
                messagebox.showinfo("OK", f"Đã chuyển đổi và lưu tại: {save_path}")
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # ------ Helper Methods ------ #

    def _canonicalize_url(self, url: str) -> str:
        if "github.com" in url and "/blob/" in url: return url.replace("github.com",
                                                                       "raw.githubusercontent.com").replace("/blob/",
                                                                                                            "/")
        if "huggingface.co" in url: return url.replace("/blob/", "/resolve/")
        return url

    def _default_xy(self, df: pd.DataFrame) -> pd.DataFrame:
        num_df = df.select_dtypes(include=np.number)
        if num_df.shape[1] >= 2: return num_df.iloc[:, [0, 1]]
        return df if num_df.empty else num_df.iloc[:, [0]]

    def _is_number(self, val):
        return isinstance(val, (int, float, np.number))

    def _looks_like_parquet(self, bio: io.BytesIO) -> bool:
        pos = bio.tell()
        bio.seek(0);
        start = bio.read(4);
        bio.seek(-4, io.SEEK_END);
        end = bio.read(4)
        bio.seek(pos)
        return start == b"PAR1" and end == b"PAR1"

    def _numeric_columns_from_db(self, cols):
        try:
            cur = self.conn.cursor();
            nums = []
            for c in cols:
                cur.execute(f'SELECT "{c}" FROM data LIMIT 50')
                vals = [v[0] for v in cur.fetchall()]
                if all(self._is_number(v) for v in vals if v is not None): nums.append(c)
            return nums
        except Exception:
            return []

    def _plot_df(self, df: pd.DataFrame):
        self.ax.clear()
        num_df = df.select_dtypes(include=np.number)
        if num_df.shape[1] >= 2:
            x, y = num_df.iloc[:, 0], num_df.iloc[:, 1]
            self.ax.plot(x, y, marker='o', linestyle='-', markersize=4)
            self.ax.set_xlabel(num_df.columns[0]);
            self.ax.set_ylabel(num_df.columns[1])
        elif num_df.shape[1] == 1:
            y = num_df.iloc[:, 0]
            self.ax.plot(y)
            self.ax.set_xlabel("Index");
            self.ax.set_ylabel(num_df.columns[0])
        else:
            self.ax.text(0.5, 0.5, "Không có dữ liệu số để vẽ.", ha='center', va='center')
        self.ax.grid(True, linestyle='--', alpha=0.6);
        self.fig.tight_layout();
        self.canvas.draw()

    def _set_conn(self, conn: sqlite3.Connection, path: str):
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
        self.conn, self.db_path = conn, path
        self.db_label.config(text=f"DB: {os.path.basename(path)}")

    def _show_df(self, df: pd.DataFrame):
        self.tree.delete(*self.tree.get_children())
        self.tree['columns'] = list(df.columns)
        for c in df.columns:
            self.tree.heading(c, text=c);
            self.tree.column(c, width=120, anchor=tk.W)
        for row in df.head(1000).itertuples(index=False):
            self.tree.insert('', tk.END, values=list(row))

    def _table_columns(self):
        try:
            cur = self.conn.cursor();
            cur.execute("PRAGMA table_info(data)")
            return [r[1] for r in cur.fetchall()]
        except Exception:
            return []

    def _train_model(self, df: pd.DataFrame):
        if "product" not in df.columns or "up_next" not in df.columns:
            messagebox.showwarning("Cảnh báo", "Thiếu cột 'product' hoặc 'up_next' để huấn luyện.")
            self.clf = None
            return
        try:
            self.clf = Pipeline([("tfidf", TfidfVectorizer()), ("logreg", LogisticRegression())])
            self.clf.fit(df["product"], df["up_next"])
            messagebox.showinfo("Thông tin", f"Đã huấn luyện xong mô hình trên {len(df)} dòng dữ liệu.")
        except Exception as e:
            messagebox.showerror("Lỗi huấn luyện", str(e))
            self.clf = None


if __name__ == "__main__":
    app = App()
    app.mainloop()