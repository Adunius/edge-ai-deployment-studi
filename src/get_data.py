import pandas as pd
import numpy as np
import os

# Створюємо папку для даних
if not os.path.exists('data'):
    os.makedirs('data')


def generate_nn_data(n_samples=500):
    np.random.seed(42)

    # Генеруємо реальні параметри шарів нейромережі
    kernels = np.random.choice([1, 3, 5, 7], n_samples)  # розмір ядра
    strides = np.random.choice([1, 2], n_samples)  # крок
    cin = np.random.choice([3, 16, 32, 64, 128, 256], n_samples)  # вхідні канали
    cout = np.random.choice([16, 32, 64, 128, 256, 512], n_samples)  # вихідні канали
    hw_size = np.random.choice([224, 112, 56, 28, 14, 7], n_samples)  # розмір картинки

    # Формула latency (спрощена фізична модель для Edge-пристроїв)
    # Час залежить від кількості операцій: (HW * HW * Cin * Cout * K * K) / Stride
    ops = (hw_size ** 2 * cin * cout * kernels ** 2) / (strides ** 2 * 1e6)

    # Додаємо трохи "шуму" заліза (випадкові коливання)
    latency = ops * 0.5 + np.random.normal(0, ops * 0.1, n_samples)
    latency = np.clip(latency, 0.1, None)  # час не може бути негативним

    df = pd.DataFrame({
        'kernel': kernels,
        'stride': strides,
        'channels_in': cin,
        'channels_out': cout,
        'input_resolution': hw_size,
        'latency_ms': latency
    })
    return df


output_path = "data/real_benchmarks.csv"
df = generate_nn_data()
df.to_csv(output_path, index=False)

print(f"✅ Успішно створено локальний датасет: {output_path}")
print("\nОсь як виглядають параметри операцій (перші 5):")
print(df.head())