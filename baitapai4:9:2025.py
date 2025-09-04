# --- NHẬP CÁC THƯ VIỆN CẦN THIẾT ---
import pandas as pd
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.utils import to_categorical
import gradio as gr
import warnings
warnings.filterwarnings('ignore')

# --- BƯỚC 1: TẢI VÀ CHUẨN BỊ DỮ LIỆU ---
print("[1/3] Đang tải và chuẩn bị dữ liệu...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
columns = ['Sex', 'Length', 'Diameter', 'Height', 'WholeWeight', 'ShuckedWeight', 'VisceraWeight', 'ShellWeight', 'Rings']
df = pd.read_csv(url, names=columns)
df = df[df['Height'] != 0]

# Chuyển đổi bài toán: chia số vòng (Rings) thành 3 nhóm tuổi
bins = [0, 8, 12, 30]
labels = ['Non', 'Trưởng thành', 'Già']
df['AgeGroup'] = pd.cut(df['Rings'], bins=bins, labels=labels, right=True)
df.dropna(inplace=True)

# Tính toán số tuổi trung bình cho mỗi nhóm để ước tính
avg_age_map = {
    'Non': df[df['AgeGroup'] == 'Non']['Rings'].mean() + 1.5,
    'Trưởng thành': df[df['AgeGroup'] == 'Trưởng thành']['Rings'].mean() + 1.5,
    'Già': df[df['AgeGroup'] == 'Già']['Rings'].mean() + 1.5
}

X = df.drop(['Rings', 'AgeGroup'], axis=1)
y = df['AgeGroup']

# Mã hóa dữ liệu
encoder_X = LabelEncoder()
X['Sex'] = encoder_X.fit_transform(X['Sex'])

encoder_y = LabelEncoder()
y_encoded = encoder_y.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# --- BƯỚC 2: HUẤN LUYỆN MÔ HÌNH ---
print("\n[2/3] Đang chuẩn bị và huấn luyện mô hình...")
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Xây dựng kiến trúc mô hình
model = Sequential([
    Dense(256, activation='relu', input_shape=[X_train.shape[1]]),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

print("\nBắt đầu quá trình huấn luyện (150 epochs):")
model.fit(X_train, y_train,
          epochs=150,
          batch_size=32,
          validation_data=(X_test, y_test),
          verbose=1)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n[2/3] Huấn luyện hoàn tất - Độ chính xác cuối cùng: {accuracy * 100:.2f}%")


# --- BƯỚC 3: XÂY DỰNG VÀ CHẠY GIAO DIỆN ---
print("\n[3/3] Đang khởi tạo giao diện Gradio...")

# Hàm dự đoán trả về cả nhóm tuổi và tuổi ước tính
def predict_age_info(sex, length, diameter, height, whole_weight, shucked_weight, viscera_weight, shell_weight):
    input_df = pd.DataFrame({
        'Sex': [sex], 'Length': [length], 'Diameter': [diameter], 'Height': [height],
        'WholeWeight': [whole_weight], 'ShuckedWeight': [shucked_weight],
        'VisceraWeight': [viscera_weight], 'ShellWeight': [shell_weight]
    })
    
    input_df['Sex'] = encoder_X.transform(input_df['Sex'])
    input_scaled = scaler.transform(input_df)
    
    # Dự đoán nhóm tuổi
    prediction_probabilities = model.predict(input_scaled, verbose=0)[0]
    predicted_index = np.argmax(prediction_probabilities)
    predicted_label = encoder_y.inverse_transform([predicted_index])[0]
    
    # Ước tính tuổi gần đúng dựa trên nhóm tuổi đã dự đoán
    estimated_age = avg_age_map[predicted_label]
    
    return predicted_label, f"~ {estimated_age:.1f} năm"

# Thiết kế giao diện theo yêu cầu mới
with gr.Blocks(theme=gr.themes.Default()) as demo:
    # Label chính đã được thay đổi
    gr.Markdown("# Ứng dụng Phân loại Tuổi Bào ngư")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Nhập thông số")
            sex_input = gr.Radio(encoder_X.classes_.tolist(), label="Giới tính", value='M')
            length_input = gr.Slider(0.0, 1.0, label="Chiều dài (mm)", value=0.55)
            diameter_input = gr.Slider(0.0, 1.0, label="Đường kính (mm)", value=0.45)
            height_input = gr.Slider(0.0, 0.5, label="Chiều cao (mm)", value=0.15)
            whole_weight_input = gr.Slider(0.0, 3.0, label="Tổng trọng lượng (gram)", value=0.8)
            shucked_weight_input = gr.Slider(0.0, 1.5, label="Trọng lượng thịt (gram)", value=0.35)
            viscera_weight_input = gr.Slider(0.0, 0.8, label="Trọng lượng nội tạng (gram)", value=0.18)
            shell_weight_input = gr.Slider(0.0, 1.0, label="Trọng lượng vỏ (gram)", value=0.24)
            predict_btn = gr.Button("Phân loại", variant="primary")

        with gr.Column():
            gr.Markdown("### Kết quả Dự đoán")
            # Output 1: Nhóm tuổi
            group_output_label = gr.Label(label="Nhóm tuổi Dự đoán")
            # Output 2: Tuổi ước tính
            age_output_label = gr.Textbox(label="Tuổi Ước tính (gần đúng)", interactive=False)
            

    # Liên kết nút bấm với hàm dự đoán, với 2 output
    predict_btn.click(
        fn=predict_age_info,
        inputs=[sex_input, length_input, diameter_input, height_input, 
                whole_weight_input, shucked_weight_input, viscera_weight_input, shell_weight_input],
        outputs=[group_output_label, age_output_label]
    )

demo.launch(share=True)