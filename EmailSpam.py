import os
import re
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple
import threading
from datetime import datetime

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.naive_bayes import MultinomialNB

# Modern GUI imports
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# -------------------------
# Enhanced ML utilities
# -------------------------

LABEL_MAP = {"spam": 0, "ham": 1}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
DEFAULT_MODEL_FILE = "spam_detector_enhanced.joblib"


def preprocess_text(text: str) -> str:
    """Enhanced text preprocessing"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', ' ', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    
    # Remove phone numbers
    text = re.sub(r'[\+]?[1-9]?[0-9]{7,14}', ' ', text)
    
    # Remove excessive punctuation
    text = re.sub(r'[!]{2,}', '!', text)
    text = re.sub(r'[?]{2,}', '?', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Enhanced dataframe cleaning with better preprocessing"""
    df = df.copy()
    
    # Handle different column name variations
    columns = df.columns.str.lower().str.strip()
    df.columns = columns
    
    # Try to identify label and text columns
    label_col = None
    text_col = None
    
    for col in df.columns:
        if col in ['category', 'label', 'class']:
            label_col = col
        if col in ['message', 'text', 'email', 'content', 'sms']:
            text_col = col
    
    if label_col is None or text_col is None:
        # Fallback: assume first two columns
        if len(df.columns) >= 2:
            label_col = df.columns[0]
            text_col = df.columns[1]
        else:
            raise ValueError("CSV must contain at least 2 columns (label and text)")
    
    # Standardize column names
    df = df.rename(columns={label_col: 'category', text_col: 'message'})

    # Enhanced text preprocessing
    df["message"] = df["message"].fillna("").astype(str)
    df["message"] = df["message"].apply(preprocess_text)
    df = df[df["message"].str.strip() != ""]

    # Normalize labels and filter to spam/ham only
    df["category"] = df["category"].astype(str).str.lower().str.strip()
    df = df[df["category"].isin(LABEL_MAP.keys())]

    # Map labels to ints
    df["label"] = df["category"].map(LABEL_MAP).astype(int)

    # Remove exact duplicates
    df = df.drop_duplicates(subset=["message", "label"]).reset_index(drop=True)
    
    return df[["message", "label"]]


def build_ensemble_pipeline() -> Pipeline:
    """Build an optimized ensemble pipeline - REDUCED COMPLEXITY FOR SPEED"""
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),  # Reduced from (1,3)
            min_df=2,  # Reduced from 3
            max_df=0.95,  # Increased from 0.9
            max_features=3000,  # Reduced from 10000
        )),
        ('clf', LogisticRegression(
            max_iter=200,  # Reduced from 500
            C=1.0,
            class_weight='balanced',
            solver='liblinear'
        ))
    ])


def build_simple_pipeline() -> Pipeline:
    """Build a simpler, faster pipeline"""
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=2000,  # Reduced from 5000
        )),
        ('clf', LogisticRegression(
            max_iter=200,  # Reduced from 300
            C=2.0,
            class_weight='balanced',
            solver='liblinear',
        ))
    ])


@dataclass
class TrainResult:
    accuracy_train: float
    accuracy_test: float
    f1_score: float
    roc_auc: float
    report: str
    cm: np.ndarray
    model: Pipeline  # CRITICAL FIX: Store the trained model
    training_time: float


def train_and_evaluate(df: pd.DataFrame, use_ensemble: bool = True) -> TrainResult:
    """Enhanced training with better metrics and timing - FIXED TO RETURN TRAINED MODEL"""
    start_time = datetime.now()
    
    df = clean_df(df)
    
    # CRITICAL FIX: Limit dataset size for faster training
    if len(df) > 5000:
        print(f"Large dataset detected ({len(df)} samples). Using sample of 5000 for faster training.")
        df = df.sample(n=5000, random_state=42)
    
    X = df["message"].values
    y = df["label"].values

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build and train pipeline
    pipe = build_ensemble_pipeline() if use_ensemble else build_simple_pipeline()
    
    print(f"Training on {len(X_train)} samples...")
    pipe.fit(X_train, y_train)
    print("Training complete!")

    # Evaluate
    y_pred_tr = pipe.predict(X_train)
    y_pred_te = pipe.predict(X_test)
    y_proba_te = pipe.predict_proba(X_test)[:, 1]

    acc_tr = accuracy_score(y_train, y_pred_tr)
    acc_te = accuracy_score(y_test, y_pred_te)
    f1 = f1_score(y_test, y_pred_te)
    roc_auc = roc_auc_score(y_test, y_proba_te)
    cm = confusion_matrix(y_test, y_pred_te)
    report = classification_report(
        y_test, y_pred_te, target_names=["spam", "ham"]
    )

    training_time = (datetime.now() - start_time).total_seconds()

    return TrainResult(
        accuracy_train=acc_tr,
        accuracy_test=acc_te,
        f1_score=f1,
        roc_auc=roc_auc,
        report=report,
        cm=cm,
        model=pipe,  # CRITICAL FIX: Return the trained model
        training_time=training_time
    )


# -------------------------
# Modern GUI Application
# -------------------------

class ModernSpamDetectorGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("🛡️ Advanced Spam Detection System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # Configure styles
        self.setup_styles()
        
        self.model: Optional[Pipeline] = None
        self.last_result: Optional[TrainResult] = None
        
        # Create the interface
        self.create_interface()
        
        # Try to load default model
        self.load_default_model()
    
    def setup_styles(self):
        """Setup modern styling"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        style.configure('Title.TLabel', font=('Segoe UI', 16, 'bold'), foreground='#2c3e50')
        style.configure('Header.TLabel', font=('Segoe UI', 12, 'bold'), foreground='#34495e')
        style.configure('Info.TLabel', font=('Segoe UI', 10), foreground='#7f8c8d')
        style.configure('Success.TLabel', font=('Segoe UI', 11, 'bold'), foreground='#27ae60')
        style.configure('Warning.TLabel', font=('Segoe UI', 11, 'bold'), foreground='#e74c3c')
        
        style.configure('Modern.TButton', padding=(20, 10))
        style.configure('Action.TButton', font=('Segoe UI', 10, 'bold'))
    
    def create_interface(self):
        """Create the modern interface"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="🛡️ Advanced Spam Detection System", 
                               style='Title.TLabel')
        title_label.pack(pady=(0, 20))
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Training tab
        self.create_training_tab()
        
        # Prediction tab
        self.create_prediction_tab()
        
        # Analytics tab
        self.create_analytics_tab()
        
    def create_training_tab(self):
        """Create the training interface"""
        train_frame = ttk.Frame(self.notebook, padding="20")
        self.notebook.add(train_frame, text="🎯 Model Training")
        
        # Training controls
        control_frame = ttk.LabelFrame(train_frame, text="Training Controls", padding="15")
        control_frame.pack(fill=tk.X, pady=(0, 20))
        
        # File selection
        file_frame = ttk.Frame(control_frame)
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(file_frame, text="📁 Load Training Data (CSV)", 
                  command=self.load_and_train, style='Modern.TButton').pack(side=tk.LEFT, padx=(0, 10))
        
        self.ensemble_var = tk.BooleanVar(value=False)  # Changed to False for faster training
        ttk.Checkbutton(file_frame, text="Use Ensemble Model (Better Accuracy)", 
                       variable=self.ensemble_var).pack(side=tk.LEFT, padx=10)
        
        # Model management
        model_frame = ttk.Frame(control_frame)
        model_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(model_frame, text="💾 Save Model", 
                  command=self.save_model, style='Action.TButton').pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(model_frame, text="📂 Load Model", 
                  command=self.load_model, style='Action.TButton').pack(side=tk.LEFT, padx=5)
        
        self.status_var = tk.StringVar(value="No model loaded")
        ttk.Label(model_frame, textvariable=self.status_var, 
                 style='Info.TLabel').pack(side=tk.LEFT, padx=(20, 0))
        
        # Progress bar
        self.progress_var = tk.StringVar(value="Ready")
        ttk.Label(control_frame, textvariable=self.progress_var, 
                 style='Info.TLabel').pack(pady=(10, 0))
        
        self.progress_bar = ttk.Progressbar(control_frame, mode='indeterminate')
        self.progress_bar.pack(fill=tk.X, pady=(5, 0))
        
        # Results display
        results_frame = ttk.LabelFrame(train_frame, text="Training Results", padding="15")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.results_text = scrolledtext.ScrolledText(results_frame, height=15, 
                                                     font=('Consolas', 10))
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
    def create_prediction_tab(self):
        """Create the prediction interface"""
        pred_frame = ttk.Frame(self.notebook, padding="20")
        self.notebook.add(pred_frame, text="🔍 Email Classification")
        
        # Input section
        input_frame = ttk.LabelFrame(pred_frame, text="Email Content", padding="15")
        input_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 20))
        
        # Toolbar
        toolbar = ttk.Frame(input_frame)
        toolbar.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(toolbar, text="🗑️ Clear", command=self.clear_text).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="📋 Paste", command=self.paste_text).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="📖 Load Sample", command=self.load_sample_text).pack(side=tk.LEFT, padx=5)
        
        # Text input
        self.text_input = scrolledtext.ScrolledText(input_frame, height=12, 
                                                   font=('Segoe UI', 11), wrap=tk.WORD)
        self.text_input.pack(fill=tk.BOTH, expand=True)
        
        # Prediction section
        pred_section = ttk.LabelFrame(pred_frame, text="Classification Result", padding="15")
        pred_section.pack(fill=tk.X)
        
        # Predict button
        predict_frame = ttk.Frame(pred_section)
        predict_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Button(predict_frame, text="🔍 Classify Email", 
                  command=self.predict_email, style='Modern.TButton').pack(side=tk.LEFT)
        
        # Results display
        self.prediction_var = tk.StringVar(value="Enter email text and click 'Classify Email'")
        self.prediction_label = ttk.Label(pred_section, textvariable=self.prediction_var, 
                                         font=('Segoe UI', 12, 'bold'))
        self.prediction_label.pack(pady=10)
        
        # Confidence display
        self.confidence_frame = ttk.Frame(pred_section)
        self.confidence_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(self.confidence_frame, text="Confidence:", 
                 font=('Segoe UI', 10, 'bold')).pack(side=tk.LEFT)
        
        self.spam_conf_var = tk.StringVar(value="Spam: ---%")
        self.ham_conf_var = tk.StringVar(value="Ham: ---%")
        
        ttk.Label(self.confidence_frame, textvariable=self.spam_conf_var, 
                 foreground='#e74c3c').pack(side=tk.LEFT, padx=(10, 5))
        ttk.Label(self.confidence_frame, textvariable=self.ham_conf_var, 
                 foreground='#27ae60').pack(side=tk.LEFT, padx=5)
    
    def create_analytics_tab(self):
        """Create the analytics visualization tab"""
        analytics_frame = ttk.Frame(self.notebook, padding="20")
        self.notebook.add(analytics_frame, text="📊 Analytics")
        
        # Create matplotlib figure
        self.fig, ((self.ax1, self.ax2), (self.ax3, self.ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.patch.set_facecolor('white')
        
        self.canvas = FigureCanvasTkAgg(self.fig, analytics_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initially show placeholder
        self.show_placeholder_analytics()
    
    def show_placeholder_analytics(self):
        """Show placeholder analytics"""
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.clear()
            ax.text(0.5, 0.5, 'Train a model to see analytics', 
                   ha='center', va='center', fontsize=12, alpha=0.5)
            ax.set_xticks([])
            ax.set_yticks([])
        
        self.canvas.draw()
    
    def update_analytics(self, result: TrainResult):
        """Update analytics visualizations"""
        # Clear all axes
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.clear()
        
        # Confusion Matrix
        sns.heatmap(result.cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Spam', 'Ham'], yticklabels=['Spam', 'Ham'], ax=self.ax1)
        self.ax1.set_title('Confusion Matrix')
        self.ax1.set_ylabel('True Label')
        self.ax1.set_xlabel('Predicted Label')
        
        # Metrics comparison
        metrics = ['Accuracy', 'F1-Score', 'ROC-AUC']
        values = [result.accuracy_test, result.f1_score, result.roc_auc]
        colors = ['#3498db', '#2ecc71', '#e74c3c']
        
        bars = self.ax2.bar(metrics, values, color=colors, alpha=0.7)
        self.ax2.set_title('Model Performance Metrics')
        self.ax2.set_ylim(0, 1)
        self.ax2.set_ylabel('Score')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            self.ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                         f'{value:.3f}', ha='center', va='bottom')
        
        # Training vs Test Accuracy
        acc_data = ['Training', 'Testing']
        acc_values = [result.accuracy_train, result.accuracy_test]
        colors = ['#9b59b6', '#f39c12']
        
        self.ax3.bar(acc_data, acc_values, color=colors, alpha=0.7)
        self.ax3.set_title('Training vs Testing Accuracy')
        self.ax3.set_ylim(0, 1)
        self.ax3.set_ylabel('Accuracy')
        
        for i, v in enumerate(acc_values):
            self.ax3.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # Model summary
        self.ax4.text(0.1, 0.8, 'Model Performance Summary', fontsize=14, fontweight='bold')
        self.ax4.text(0.1, 0.6, f'Test Accuracy: {result.accuracy_test:.3f}', fontsize=12)
        self.ax4.text(0.1, 0.5, f'F1-Score: {result.f1_score:.3f}', fontsize=12)
        self.ax4.text(0.1, 0.4, f'ROC-AUC: {result.roc_auc:.3f}', fontsize=12)
        self.ax4.text(0.1, 0.3, f'Training Time: {result.training_time:.2f}s', fontsize=12)
        self.ax4.set_xlim(0, 1)
        self.ax4.set_ylim(0, 1)
        self.ax4.axis('off')
        
        plt.tight_layout()
        self.canvas.draw()
    
    # Training methods
    def load_and_train(self):
        """Load CSV and train model in background thread"""
        path = filedialog.askopenfilename(
            title="Select Training Data CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not path:
            return
        
        # Start training in background thread
        self.progress_var.set("Loading data and training model...")
        self.progress_bar.start()
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, "Training started...\n")
        
        def train_worker():
            try:
                df = pd.read_csv(path)
                self.root.after(0, lambda: self.results_text.insert(tk.END, f"Loaded {len(df)} samples\n"))
                
                result = train_and_evaluate(df, use_ensemble=self.ensemble_var.get())
                
                # Update UI in main thread
                self.root.after(0, lambda: self.on_training_complete(result, len(df)))
                
            except Exception as e:
                self.root.after(0, lambda: self.on_training_error(str(e)))
        
        threading.Thread(target=train_worker, daemon=True).start()
    
    def on_training_complete(self, result: TrainResult, data_size: int):
        """Handle training completion - CRITICAL FIX: Use the trained model from result"""
        self.progress_bar.stop()
        self.progress_var.set("Training completed successfully!")
        
        # CRITICAL FIX: Use the trained model from the result
        self.model = result.model
        self.last_result = result
        
        # Update status
        model_type = "Ensemble" if self.ensemble_var.get() else "Simple"
        self.status_var.set(f"{model_type} model trained | {data_size} samples | Acc: {result.accuracy_test:.3f}")
        
        # Display results
        self.display_training_results(result)
        
        # Update analytics
        self.update_analytics(result)
        
        # Auto-save model
        try:
            joblib.dump(self.model, DEFAULT_MODEL_FILE)
            self.results_text.insert(tk.END, f"\n✅ Model auto-saved to {DEFAULT_MODEL_FILE}\n")
        except Exception as e:
            self.results_text.insert(tk.END, f"\n⚠️ Could not auto-save model: {e}\n")
    
    def on_training_error(self, error_msg: str):
        """Handle training error"""
        self.progress_bar.stop()
        self.progress_var.set("Training failed")
        messagebox.showerror("Training Error", f"Failed to train model:\n{error_msg}")
        self.results_text.insert(tk.END, f"\n❌ Error: {error_msg}\n")
    
    def display_training_results(self, result: TrainResult):
        """Display training results in the text widget"""
        self.results_text.delete(1.0, tk.END)
        
        results_text = f"""
🎯 TRAINING COMPLETED SUCCESSFULLY
{'=' * 50}

📊 PERFORMANCE METRICS:
{'─' * 25}
• Training Accuracy:   {result.accuracy_train:.4f}
• Testing Accuracy:    {result.accuracy_test:.4f}
• F1-Score:           {result.f1_score:.4f}
• ROC-AUC Score:      {result.roc_auc:.4f}
• Training Time:      {result.training_time:.2f} seconds

📈 DETAILED CLASSIFICATION REPORT:
{'─' * 35}
{result.report}

🔢 CONFUSION MATRIX:
{'─' * 20}
{result.cm}
(Rows = True Labels, Columns = Predicted Labels)

✅ Model ready for email classification!
"""
        
        self.results_text.insert(1.0, results_text)
    
    # Model management
    def save_model(self):
        """Save the trained model"""
        if self.model is None:
            messagebox.showwarning("No Model", "Train or load a model first.")
            return
            
        path = filedialog.asksaveasfilename(
            defaultextension=".joblib",
            initialfile=DEFAULT_MODEL_FILE,
            filetypes=[("Joblib files", "*.joblib"), ("All files", "*.*")]
        )
        if not path:
            return
            
        try:
            joblib.dump(self.model, path)
            messagebox.showinfo("Success", f"Model saved to {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))
    
    def load_model(self):
        """Load a saved model"""
        path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("Joblib files", "*.joblib"), ("All files", "*.*")]
        )
        if not path:
            return
            
        try:
            self.model = joblib.load(path)
            self.status_var.set(f"Loaded model: {Path(path).name}")
            messagebox.showinfo("Success", "Model loaded successfully!")
        except Exception as e:
            messagebox.showerror("Load Error", str(e))
    
    def load_default_model(self):
        """Try to load the default model"""
        if os.path.exists(DEFAULT_MODEL_FILE):
            try:
                self.model = joblib.load(DEFAULT_MODEL_FILE)
                self.status_var.set(f"Loaded default model")
            except Exception:
                pass
    
    # Prediction methods
    def predict_email(self):
        """Predict if email is spam or ham"""
        text = self.text_input.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("Input Required", "Please enter email text to classify.")
            return
            
        if self.model is None:
            messagebox.showwarning("No Model", "Please train or load a model first.")
            return
        
        try:
            # Preprocess the text
            processed_text = preprocess_text(text)
            
            if not processed_text:
                messagebox.showwarning("Invalid Input", "Text becomes empty after preprocessing.")
                return
            
            # Make prediction
            prediction = self.model.predict([processed_text])[0]
            probabilities = self.model.predict_proba([processed_text])[0]
            
            # Update display
            label = INV_LABEL_MAP[prediction].upper()
            confidence = probabilities[prediction]
            
            if prediction == 0:  # Spam
                self.prediction_var.set(f"🚨 SPAM DETECTED ({confidence:.1%} confident)")
                self.prediction_label.configure(foreground='#e74c3c')
            else:  # Ham
                self.prediction_var.set(f"✅ LEGITIMATE EMAIL ({confidence:.1%} confident)")
                self.prediction_label.configure(foreground='#27ae60')
            
            # Update confidence display
            self.spam_conf_var.set(f"Spam: {probabilities[0]:.1%}")
            self.ham_conf_var.set(f"Ham: {probabilities[1]:.1%}")
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Failed to classify email:\n{str(e)}")
    
    def clear_text(self):
        """Clear the text input"""
        self.text_input.delete("1.0", tk.END)
        self.prediction_var.set("Enter email text and click 'Classify Email'")
        self.spam_conf_var.set("Spam: ---%")
        self.ham_conf_var.set("Ham: ---%")
        self.prediction_label.configure(foreground='#34495e')
    
    def paste_text(self):
        """Paste text from clipboard"""
        try:
            text = self.root.clipboard_get()
            self.text_input.delete("1.0", tk.END)
            self.text_input.insert("1.0", text)
        except tk.TclError:
            messagebox.showinfo("Clipboard Empty", "No text found in clipboard.")
    
    def load_sample_text(self):
        """Load a sample email for testing"""
        samples = [
            "Congratulations! You've won $1,000,000! Click here to claim your prize now! Limited time offer!!!",
            "Hi John, Hope you're doing well. Can we schedule a meeting for next Tuesday to discuss the project?",
            "URGENT: Your account will be suspended! Click this link immediately to verify your information.",
            "Thank you for your purchase. Your order #12345 will be shipped within 2-3 business days."
        ]
        
        import random
        sample = random.choice(samples)
        self.text_input.delete("1.0", tk.END)
        self.text_input.insert("1.0", sample)


def main():
    """Main application entry point"""
    root = tk.Tk()
    app = ModernSpamDetectorGUI(root)
    
    # Center the window
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (1200 // 2)
    y = (root.winfo_screenheight() // 2) - (800 // 2)
    root.geometry(f"1200x800+{x}+{y}")
    
    root.mainloop()


if __name__ == "__main__":
    main()