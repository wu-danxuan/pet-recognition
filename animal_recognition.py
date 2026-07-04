import os
os.environ['PYTHONUSERBASE'] = 'C:\\pyenv'

import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
from PIL import Image, ImageTk
import json
import hashlib
import random
from datetime import datetime
import shutil

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
    from tensorflow.keras.preprocessing.image import img_to_array, load_img
    from tensorflow.keras.callbacks import Callback
    import numpy as np
    DEEP_LEARNING_AVAILABLE = True
except ImportError:
    DEEP_LEARNING_AVAILABLE = False
    print("警告：未安装TensorFlow，将使用简单匹配模式")

try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi']  # 中文字体
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    import seaborn as sns
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("警告：未安装matplotlib，曲线图表将不可用")

try:
    from sklearn.metrics import confusion_matrix, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("警告：未安装scikit-learn")

# 数据集路径
DATASET_PATH = "F:\\animal\\oxford-iiit-pet\\images"

# 配置文件
LEARN_DATA_FILE = "pet_learn_data.json"
MODEL_FILE = "pet_cnn_model_37.h5"
TRAINING_HISTORY_FILE = "training_history_37.json"

IMAGE_SIZE = (64, 64)

# Oxford-IIIT Pet数据集中的猫品种列表
CAT_BREEDS = [
    'Abyssinian', 'Bengal', 'Birman', 'Bombay', 'British', 'Egyptian',
    'Maine', 'Persian', 'Ragdoll', 'Russian', 'Siamese', 'Sphynx'
]

# Oxford-IIIT Pet数据集中的狗品种列表
DOG_BREEDS = [
    'american', 'basset', 'beagle', 'boxer', 'chihuahua', 'english',
    'german', 'great', 'havanese', 'japanese', 'keeshond', 'leonberger',
    'miniature', 'newfoundland', 'pomeranian', 'pug', 'saint', 'samoyed',
    'scottish', 'shiba', 'staffordshire', 'wheaten', 'yorkshire'
]

# 37个品种类别
ALL_BREEDS = CAT_BREEDS + DOG_BREEDS
NUM_CLASSES = len(ALL_BREEDS)  # 37


class TrainingCallback(Callback):
    """训练回调，用于实时更新训练进度"""
    def __init__(self, app):
        super().__init__()
        self.app = app
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.app.update_training_progress(epoch, logs)


class PetRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("宠物识别系统 - 37品种分类")
        self.root.geometry("950x850")
        
        self.current_image = None
        self.current_image_path = None
        self.learn_data = self.load_learn_data()
        self.model = None
        self.training_history = self.load_training_history()
        self.is_training = False
        self.total_epochs = 0
        self.all_predictions = []
        self.all_true_labels = []
        self.all_wrong_predictions = []
        
        if DEEP_LEARNING_AVAILABLE:
            self.load_or_create_model()
        
        self.setup_ui()
    
    def load_learn_data(self):
        # 每次启动程序时不加载旧标注数据，让模型优先给出识别结果
        return {}
    
    def save_learn_data(self):
        with open(LEARN_DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.learn_data, f, ensure_ascii=False, indent=2)
    
    def load_training_history(self):
        # 每次启动程序时返回空历史，不加载旧数据
        return {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "epochs": []}
    
    def save_training_history(self):
        with open(TRAINING_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, ensure_ascii=False, indent=2)
    
    def get_image_hash(self, image_path):
        with open(image_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def get_label_from_filename(self, filename):
        """根据文件名获取品种标签"""
        breed_name = filename.split('_')[0]
        
        for i, cat_breed in enumerate(CAT_BREEDS):
            if cat_breed.lower() in breed_name.lower():
                return i
        
        for i, dog_breed in enumerate(DOG_BREEDS):
            if dog_breed.lower() in breed_name.lower():
                return len(CAT_BREEDS) + i
        
        return None
    
    def get_breed_name(self, label):
        """根据标签获取品种名称"""
        if 0 <= label < NUM_CLASSES:
            return ALL_BREEDS[label]
        return "Unknown"
    
    def create_cnn_model(self):
        """创建CNN模型用于37分类"""
        model = Sequential([
            Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
            Conv2D(32, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(256, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(NUM_CLASSES, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
    
    def load_or_create_model(self):
        if os.path.exists(MODEL_FILE):
            try:
                self.model = load_model(MODEL_FILE)
                self.model.compile(
                    optimizer='adam',
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy']
                )
                print("已加载预训练模型 (37类)")
            except Exception as e:
                print(f"加载模型失败: {e}")
                self.model = self.create_cnn_model()
                print("创建新模型 (37类)")
        else:
            self.model = self.create_cnn_model()
            print("创建新模型 (37类)")
    
    def preprocess_image(self, image_path):
        img = load_img(image_path, target_size=IMAGE_SIZE)
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        return img_array
    
    def load_dataset_images(self, max_images=2000, include_filenames=False):
        """从数据集路径加载图片"""
        images = []
        labels = []
        filenames = []
        
        if not os.path.exists(DATASET_PATH):
            messagebox.showerror("错误", f"数据集路径不存在: {DATASET_PATH}")
            return images, labels, filenames
        
        all_files = [f for f in os.listdir(DATASET_PATH) if f.endswith('.jpg')]
        
        if len(all_files) > max_images:
            selected_files = random.sample(all_files, max_images)
        else:
            selected_files = all_files
        
        for filename in selected_files:
            file_path = os.path.join(DATASET_PATH, filename)
            label = self.get_label_from_filename(filename)
            
            if label is not None:
                try:
                    img_array = self.preprocess_image(file_path)
                    images.append(img_array[0])
                    labels.append(label)
                    filenames.append(filename)
                except Exception as e:
                    print(f"加载图片失败: {filename}, {e}")
        
        print(f"成功加载 {len(images)} 张图片 ({NUM_CLASSES}类)")
        if include_filenames:
            return np.array(images), np.array(labels), filenames
        return np.array(images), np.array(labels)
    
    def setup_ui(self):
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 按钮区域
        self.button_frame = ttk.Frame(self.main_frame)
        self.button_frame.pack(pady=8)
        
        ttk.Button(self.button_frame, text="加载图片", command=self.load_image).pack(side=tk.LEFT, padx=3)
        ttk.Button(self.button_frame, text="识别宠物", command=self.recognize_pet).pack(side=tk.LEFT, padx=3)
        ttk.Button(self.button_frame, text="人工标注", command=self.manual_label).pack(side=tk.LEFT, padx=3)
        ttk.Button(self.button_frame, text="模型训练", command=self.start_batch_training).pack(side=tk.LEFT, padx=3)
        ttk.Button(self.button_frame, text="模型评估", command=self.evaluate_model).pack(side=tk.LEFT, padx=3)
        
        # 进度条
        self.progress_frame = ttk.Frame(self.main_frame)
        self.progress_frame.pack(fill=tk.X, pady=3)
        
        ttk.Label(self.progress_frame, text="进度：").pack(side=tk.LEFT, padx=3)
        self.progress_bar = ttk.Progressbar(self.progress_frame, length=350, mode='determinate')
        self.progress_bar.pack(side=tk.LEFT, padx=3)
        self.progress_text = ttk.Label(self.progress_frame, text="0/0")
        self.progress_text.pack(side=tk.LEFT, padx=3)
        
        # 主显示区域（左右分栏）
        self.display_frame = ttk.Frame(self.main_frame)
        self.display_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # 左侧：图片显示
        self.left_frame = ttk.LabelFrame(self.display_frame, text="图片预览", padding="5")
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        self.image_frame = ttk.Frame(self.left_frame, relief=tk.SUNKEN, borderwidth=2)
        self.image_frame.pack(fill=tk.BOTH, expand=True)
        
        self.image_label = ttk.Label(self.image_frame, text="请加载图片", font=('Arial', 14))
        self.image_label.pack(expand=True)
        
        # 右侧：结果显示
        self.right_frame = ttk.Frame(self.display_frame)
        self.right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 识别结果
        self.result_frame = ttk.LabelFrame(self.right_frame, text="识别结果", padding="5")
        self.result_frame.pack(fill=tk.X, pady=(0, 5))
        
        self.result_text = ttk.Label(self.result_frame, text="", font=('Arial', 14, 'bold'), foreground='blue')
        self.result_text.pack()
        
        # 指标
        self.metrics_frame = ttk.LabelFrame(self.right_frame, text="性能指标", padding="5")
        self.metrics_frame.pack(fill=tk.X, pady=(0, 5))
        
        metrics_inner = ttk.Frame(self.metrics_frame)
        metrics_inner.pack()
        
        ttk.Label(metrics_inner, text="准确率：").grid(row=0, column=0, sticky='w', padx=5)
        self.accuracy_text = ttk.Label(metrics_inner, text="0.00%", font=('Arial', 11, 'bold'), foreground='green')
        self.accuracy_text.grid(row=0, column=1, sticky='w', padx=5)
        
        ttk.Label(metrics_inner, text="置信度：").grid(row=1, column=0, sticky='w', padx=5)
        self.confidence_text = ttk.Label(metrics_inner, text="0.00%", font=('Arial', 11, 'bold'), foreground='orange')
        self.confidence_text.grid(row=1, column=1, sticky='w', padx=5)
        
        ttk.Label(metrics_inner, text="损失值：").grid(row=2, column=0, sticky='w', padx=5)
        self.loss_text = ttk.Label(metrics_inner, text="0.00", font=('Arial', 11, 'bold'), foreground='red')
        self.loss_text.grid(row=2, column=1, sticky='w', padx=5)
        
        # 曲线图表区域
        if MATPLOTLIB_AVAILABLE:
            self.chart_frame = ttk.LabelFrame(self.right_frame, text="训练曲线", padding="5")
            self.chart_frame.pack(fill=tk.BOTH, expand=True)
            
            self.fig = Figure(figsize=(5, 3), dpi=100)
            self.ax_loss = self.fig.add_subplot(121)
            self.ax_acc = self.fig.add_subplot(122)
            
            self.ax_loss.set_title('损失曲线')
            self.ax_loss.set_xlabel('轮次')
            self.ax_loss.set_ylabel('损失值')
            self.ax_loss.grid(True)
            
            self.ax_acc.set_title('准确率曲线')
            self.ax_acc.set_xlabel('轮次')
            self.ax_acc.set_ylabel('准确率')
            self.ax_acc.grid(True)
            
            self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_frame)
            self.canvas.draw()
            self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            
            self.update_charts()
        
        # 状态栏
        self.status_frame = ttk.Frame(self.main_frame)
        self.status_frame.pack(fill=tk.X, pady=3)
        
        self.status_label = ttk.Label(self.status_frame, 
            text=f"状态: {'TensorFlow已启用' if DEEP_LEARNING_AVAILABLE else 'TensorFlow未安装'} | 数据集: {DATASET_PATH} | 类别数: {NUM_CLASSES}", 
            font=('Arial', 10), foreground='green' if DEEP_LEARNING_AVAILABLE else 'red')
        self.status_label.pack(side=tk.LEFT)
    
    def update_charts(self):
        """更新曲线图表"""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        self.ax_loss.clear()
        self.ax_acc.clear()
        
        self.ax_loss.set_title('损失曲线')
        self.ax_loss.set_xlabel('轮次')
        self.ax_loss.set_ylabel('损失值')
        self.ax_loss.grid(True)
        
        self.ax_acc.set_title('准确率曲线')
        self.ax_acc.set_xlabel('轮次')
        self.ax_acc.set_ylabel('准确率')
        self.ax_acc.grid(True)
        
        if len(self.training_history["epochs"]) > 0:
            epochs = self.training_history["epochs"]
            losses = self.training_history["loss"]
            val_losses = self.training_history.get("val_loss", [])
            accuracies = self.training_history["accuracy"]
            val_accs = self.training_history.get("val_accuracy", [])
            
            self.ax_loss.plot(epochs, losses, 'r-', label='训练集', linewidth=1.5)
            if val_losses:
                self.ax_loss.plot(epochs, val_losses, 'b-', label='验证集', linewidth=1.5)
            self.ax_loss.legend(fontsize=8)
            
            self.ax_acc.plot(epochs, accuracies, 'g-', label='训练集', linewidth=1.5)
            if val_accs:
                self.ax_acc.plot(epochs, val_accs, 'm-', label='验证集', linewidth=1.5)
            self.ax_acc.legend(fontsize=8)
        else:
            self.ax_loss.text(0.5, 0.5, '暂无数据', ha='center', va='center')
            self.ax_acc.text(0.5, 0.5, '暂无数据', ha='center', va='center')
        
        self.fig.tight_layout()
        self.canvas.draw()
    
    def update_training_progress(self, epoch, logs):
        """更新训练进度"""
        self.progress_bar['value'] = (epoch + 1) / self.total_epochs * 100
        self.progress_text.config(text=f"{epoch + 1}/{self.total_epochs}")
        
        if 'loss' in logs:
            self.loss_text.config(text=f"{logs['loss']:.4f}")
        if 'accuracy' in logs:
            self.accuracy_text.config(text=f"{logs['accuracy']*100:.2f}%")
        
        self.training_history["epochs"].append(epoch + 1)
        self.training_history["loss"].append(logs.get('loss', 0))
        self.training_history["accuracy"].append(logs.get('accuracy', 0))
        self.training_history["val_loss"].append(logs.get('val_loss', 0))
        self.training_history["val_accuracy"].append(logs.get('val_accuracy', 0))
        
        self.update_charts()
        self.root.update()
    
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.gif *.bmp")]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)
            self.result_text.config(text="")
            self.accuracy_text.config(text="0.00%")
            self.confidence_text.config(text="0.00%")
            self.loss_text.config(text="0.00")
            # 清空上一次的训练曲线数据
            self.training_history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "epochs": []}
            self.update_charts()
    
    def display_image(self, file_path):
        try:
            image = Image.open(file_path)
            image.thumbnail((400, 300))
            self.current_image = ImageTk.PhotoImage(image)
            self.image_label.config(image=self.current_image, text="")
        except Exception as e:
            messagebox.showerror("错误", f"无法加载图片: {str(e)}")
    
    def recognize_pet(self):
        if not self.current_image_path:
            messagebox.showwarning("提示", "请先加载图片")
            return
        
        image_hash = self.get_image_hash(self.current_image_path)
        if image_hash in self.learn_data:
            breed = self.learn_data[image_hash]
            self.result_text.config(text=f"[已标注] {breed}")
            self.confidence_text.config(text="100.00%")
            self.accuracy_text.config(text="100.00%")
            self.loss_text.config(text="0.00")
            return
        
        if DEEP_LEARNING_AVAILABLE and self.model:
            try:
                img_array = self.preprocess_image(self.current_image_path)
                predictions = self.model.predict(img_array, verbose=0)[0]
                pred_label = np.argmax(predictions)
                confidence = predictions[pred_label] * 100
                breed_name = self.get_breed_name(pred_label)
                
                # 计算损失
                loss = -np.log(max(predictions[pred_label], 1e-10))
                
                self.confidence_text.config(text=f"{confidence:.2f}%")
                self.loss_text.config(text=f"{loss:.4f}")
                self.accuracy_text.config(text=f"{confidence:.2f}%")
                
                if confidence >= 70:
                    self.result_text.config(text=f"[模型识别] {breed_name}")
                else:
                    self.result_text.config(text=f"[低置信度] {breed_name}")
                return
            except Exception as e:
                messagebox.showerror("错误", f"预测失败: {str(e)}")
        
        self.result_text.config(text="[未知] 请使用标注")
        self.confidence_text.config(text="0.00%")
        self.accuracy_text.config(text="0.00%")
        self.loss_text.config(text="N/A")

    def manual_label(self):
        """人工标注功能"""
        if not self.current_image_path:
            messagebox.showwarning("提示", "请先加载图片")
            return

        label_window = tk.Toplevel(self.root)
        label_window.title("人工标注")
        label_window.geometry("500x650")
        label_window.transient(self.root)
        label_window.grab_set()

        ttk.Label(label_window, text="请选择图片中的宠物品种", font=('Arial', 13, 'bold')).pack(pady=10)

        selected_breed = tk.StringVar()

        # 猫品种区域
        cat_frame = ttk.LabelFrame(label_window, text="猫品种 (12种)", padding="10")
        cat_frame.pack(fill=tk.X, padx=10, pady=5)

        cat_inner = ttk.Frame(cat_frame)
        cat_inner.pack()

        for i, breed in enumerate(CAT_BREEDS):
            row = i // 3
            col = i % 3
            ttk.Radiobutton(cat_inner, text=breed, variable=selected_breed, value=breed).grid(row=row, column=col, sticky='w', padx=10, pady=3)

        # 狗品种区域
        dog_frame = ttk.LabelFrame(label_window, text="狗品种 (25种)", padding="10")
        dog_frame.pack(fill=tk.X, padx=10, pady=5)

        dog_inner = ttk.Frame(dog_frame)
        dog_inner.pack()

        for i, breed in enumerate(DOG_BREEDS):
            row = i // 3
            col = i % 3
            ttk.Radiobutton(dog_inner, text=breed, variable=selected_breed, value=breed).grid(row=row, column=col, sticky='w', padx=10, pady=3)

        def confirm_label():
            breed = selected_breed.get()
            if not breed:
                messagebox.showwarning("提示", "请选择一个品种")
                return

            image_hash = self.get_image_hash(self.current_image_path)
            self.learn_data[image_hash] = breed
            self.save_learn_data()

            label_window.destroy()
            self.result_text.config(text=f"[人工标注] {breed}")
            self.confidence_text.config(text="100.00%")
            self.accuracy_text.config(text="100.00%")
            self.loss_text.config(text="0.00")

            messagebox.showinfo("成功", f"已人工标注为: {breed}")

        ttk.Button(label_window, text="确认标注", command=confirm_label).pack(pady=15)

        # 显示当前已标注信息
        image_hash = self.get_image_hash(self.current_image_path)
        if image_hash in self.learn_data:
            existing = self.learn_data[image_hash]
            ttk.Label(label_window, text=f"当前已标注: {existing}", font=('Arial', 11), foreground='green').pack(pady=5)

    def start_batch_training(self):
        """开始批量训练"""
        if not DEEP_LEARNING_AVAILABLE:
            messagebox.showerror("错误", "TensorFlow未安装")
            return
        
        if self.is_training:
            messagebox.showwarning("提示", "训练正在进行中")
            return
        
        train_window = tk.Toplevel(self.root)
        train_window.title("训练参数设置")
        train_window.geometry("350x180")
        train_window.transient(self.root)
        train_window.grab_set()
        
        ttk.Label(train_window, text="训练参数设置", font=('Arial', 12, 'bold')).pack(pady=10)
        
        epoch_frame = ttk.Frame(train_window)
        epoch_frame.pack(pady=5)
        ttk.Label(epoch_frame, text="训练轮数：").pack(side=tk.LEFT, padx=5)
        epoch_var = tk.StringVar(value="15")
        ttk.Entry(epoch_frame, textvariable=epoch_var, width=10).pack(side=tk.LEFT, padx=5)
        
        img_frame = ttk.Frame(train_window)
        img_frame.pack(pady=5)
        ttk.Label(img_frame, text="图片数量：").pack(side=tk.LEFT, padx=5)
        img_var = tk.StringVar(value="1500")
        ttk.Entry(img_frame, textvariable=img_var, width=10).pack(side=tk.LEFT, padx=5)
        
        def start_training():
            try:
                epochs = int(epoch_var.get())
                max_images = int(img_var.get())
                train_window.destroy()
                self.do_batch_training(epochs, max_images)
            except ValueError:
                messagebox.showerror("错误", "请输入有效数字")
        
        ttk.Button(train_window, text="开始训练", command=start_training).pack(pady=15)
    
    def do_batch_training(self, epochs, max_images):
        """执行批量训练"""
        # 清空上一次训练的曲线数据
        self.training_history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "epochs": []}
        self.update_charts()

        self.is_training = True
        self.total_epochs = epochs
        self.progress_bar['value'] = 0
        self.train_btn.config(state=tk.DISABLED) if hasattr(self, 'train_btn') else None

        try:
            print("正在加载数据集...")
            images, labels = self.load_dataset_images(max_images)
            
            if len(images) == 0:
                messagebox.showerror("错误", "未加载任何图片")
                self.is_training = False
                return
            
            print(f"已加载 {len(images)} 张图片")
            
            callback = TrainingCallback(self)
            
            print("开始训练...")
            history = self.model.fit(
                images, labels,
                epochs=epochs,
                batch_size=32,
                validation_split=0.2,
                callbacks=[callback],
                verbose=0
            )
            
            self.model.save(MODEL_FILE)
            self.save_training_history()
            
            messagebox.showinfo("训练完成", 
                f"训练完成！\n\n"
                f"训练轮数: {epochs}\n"
                f"图片数量: {len(images)}\n"
                f"最终损失: {history.history['loss'][-1]:.4f}\n"
                f"最终准确率: {history.history['accuracy'][-1]*100:.2f}%")
            
        except Exception as e:
            print(f"训练出错: {e}")
            messagebox.showerror("错误", f"训练失败: {str(e)}")
        
        finally:
            self.is_training = False
            self.progress_bar['value'] = 0
            self.progress_text.config(text="完成")
    
    def evaluate_model(self):
        """评估模型：生成混淆矩阵、分类报告、错误样本"""
        if not DEEP_LEARNING_AVAILABLE or not self.model:
            messagebox.showerror("错误", "模型不可用")
            return
        
        if not SKLEARN_AVAILABLE:
            messagebox.showerror("错误", "scikit-learn未安装")
            return
        
        # 创建评估结果窗口
        eval_window = tk.Toplevel(self.root)
        eval_window.title("模型评估结果")
        eval_window.geometry("900x700")
        
        # 创建Notebook用于切换不同内容
        notebook = ttk.Notebook(eval_window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Tab 1: 混淆矩阵
        conf_frame = ttk.Frame(notebook)
        notebook.add(conf_frame, text="混淆矩阵")
        
        conf_fig = Figure(figsize=(12, 10), dpi=80)
        ax_conf = conf_fig.add_subplot(111)
        
        # 加载测试数据
        print("正在加载评估数据...")
        images, labels = self.load_dataset_images(800)
        
        if len(images) == 0:
            messagebox.showerror("错误", "无评估图片")
            eval_window.destroy()
            return
        
        # 预测
        predictions = self.model.predict(images, verbose=0)
        pred_labels = np.argmax(predictions, axis=1)
        
        # 计算混淆矩阵
        cm = confusion_matrix(labels, pred_labels)

        # 创建annotation矩阵 - 只显示对角线上的数值
        annot_matrix = np.zeros_like(cm, dtype=object)
        for i in range(len(cm)):
            for j in range(len(cm[i])):
                if i == j:  # 对角线位置
                    annot_matrix[i, j] = str(cm[i, j])
                else:  # 非对角线位置
                    annot_matrix[i, j] = ''  # 不显示数字

        # 绘制混淆矩阵热力图
        sns.heatmap(cm, annot=annot_matrix, fmt='s', cmap='Blues', ax=ax_conf,
                   xticklabels=ALL_BREEDS, yticklabels=ALL_BREEDS,
                   annot_kws={'size': 6})
        ax_conf.set_title('混淆矩阵 (37类)', fontsize=14)
        ax_conf.set_xlabel('预测标签')
        ax_conf.set_ylabel('真实标签')
        ax_conf.tick_params(axis='x', rotation=90, labelsize=6)
        ax_conf.tick_params(axis='y', rotation=0, labelsize=6)
        
        conf_canvas = FigureCanvasTkAgg(conf_fig, master=conf_frame)
        conf_canvas.draw()
        conf_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Tab 2: 分类报告
        report_frame = ttk.Frame(notebook)
        notebook.add(report_frame, text="分类报告")
        
        report_text = scrolledtext.ScrolledText(report_frame, wrap=tk.WORD, width=100, height=35, font=('Courier', 9))
        report_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 生成分类报告
        report = classification_report(labels, pred_labels, target_names=ALL_BREEDS, digits=4)
        
        report_header = "=" * 80 + "\n"
        report_header += "分类报告 - 37种宠物品种\n"
        report_header += "=" * 80 + "\n\n"
        
        # 解析并格式化报告
        lines = report.split('\n')
        formatted_report = report_header
        
        formatted_report += f"{'类别':<20} {'精确率':>10} {'召回率':>10} {'F1分数':>10} {'样本数':>10}\n"
        formatted_report += "-" * 80 + "\n"
        
        for line in lines:
            if line.strip():
                parts = line.split()
                if len(parts) >= 4:
                    class_name = ' '.join(parts[:-3])
                    precision = parts[-3]
                    recall = parts[-2]
                    f1 = parts[-1]
                    support = 'N/A'
                    formatted_report += f"{class_name:<20} {precision:>10} {recall:>10} {f1:>10} {support:>10}\n"
                else:
                    formatted_report += line + "\n"
        
        # 添加汇总统计
        correct = np.sum(pred_labels == labels)
        total = len(labels)
        overall_acc = correct / total * 100
        
        formatted_report += "\n" + "=" * 80 + "\n"
        formatted_report += f"总体准确率: {overall_acc:.2f}% ({correct}/{total})\n"
        formatted_report += "=" * 80 + "\n"
        
        report_text.insert(1.0, formatted_report)
        report_text.config(state=tk.DISABLED)
        
        # Tab 3: 错误分类样本
        error_frame = ttk.Frame(notebook)
        notebook.add(error_frame, text="错误样本")
        
        error_text = scrolledtext.ScrolledText(error_frame, wrap=tk.WORD, width=100, height=35, font=('Courier', 9))
        error_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 收集错误分类样本
        wrong_indices = np.where(pred_labels != labels)[0]
        
        error_header = "=" * 80 + "\n"
        error_header += f"错误分类样本 - 总计: {len(wrong_indices)} 个错误\n"
        error_header += "=" * 80 + "\n\n"
        
        error_content = error_header
        
        # 批量输出错误样本
        error_content += f"{'序号':<5} {'真实标签':<20} {'预测标签':<20} {'置信度':<12}\n"
        error_content += "-" * 80 + "\n"
        
        for i, idx in enumerate(wrong_indices[:100]):  # 限制最多显示100个
            true_label = self.get_breed_name(labels[idx])
            pred_label = self.get_breed_name(pred_labels[idx])
            confidence = predictions[idx][pred_labels[idx]] * 100
            error_content += f"{i+1:<5} {true_label:<20} {pred_label:<20} {confidence:>10.2f}%\n"
        
        if len(wrong_indices) > 100:
            error_content += f"\n... 还有 {len(wrong_indices) - 100} 个错误\n"
        
        # 统计各类别的错误情况
        error_content += "\n" + "=" * 80 + "\n"
        error_content += "按类别错误分析\n"
        error_content += "=" * 80 + "\n\n"
        
        # 统计每类的错误数
        wrong_counts = {}
        for idx in wrong_indices:
            true_label = self.get_breed_name(labels[idx])
            if true_label not in wrong_counts:
                wrong_counts[true_label] = {'total': 0, 'preds': {}}
            wrong_counts[true_label]['total'] += 1
            pred_label = self.get_breed_name(pred_labels[idx])
            if pred_label not in wrong_counts[true_label]['preds']:
                wrong_counts[true_label]['preds'][pred_label] = 0
            wrong_counts[true_label]['preds'][pred_label] += 1
        
        # 按错误数排序
        sorted_errors = sorted(wrong_counts.items(), key=lambda x: x[1]['total'], reverse=True)
        
        for breed, data in sorted_errors:
            error_content += f"\n{breed} (错误总数: {data['total']}):\n"
            for pred_breed, count in sorted(data['preds'].items(), key=lambda x: x[1], reverse=True):
                error_content += f"  -> 错误分类为 {pred_breed}: {count}\n"
        
        error_text.insert(1.0, error_content)
        error_text.config(state=tk.DISABLED)
        
        # 保存错误样本到文件
        error_log_path = "misclassified_samples.txt"
        with open(error_log_path, 'w', encoding='utf-8') as f:
            f.write(error_content)
        
        print(f"\n错误样本已保存到: {error_log_path}")
        print(f"总错误数: {len(wrong_indices)} / {total}")


if __name__ == "__main__":
    root = tk.Tk()
    app = PetRecognitionApp(root)
    root.mainloop()
