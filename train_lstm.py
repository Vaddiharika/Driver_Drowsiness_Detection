import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import ModelCheckpoint

# ------------------- Simulated Data -------------------
def simulate_data(num_samples=1000, seq_len=30):
    X = []
    y = []
    for _ in range(num_samples):
        # Alert sequence: EAR mostly above 0.3
        if np.random.rand() < 0.5:
            seq = np.random.uniform(0.3, 0.35, seq_len)
            label = 0
        # Drowsy sequence: EAR drops below 0.25 at some points
        else:
            seq = np.random.uniform(0.2, 0.35, seq_len)
            label = 1
        X.append(seq)
        y.append(label)
    return np.array(X), np.array(y)

X, y = simulate_data()
X = X.reshape((X.shape[0], X.shape[1], 1))

# ------------------- Build LSTM -------------------
model = Sequential()
model.add(LSTM(64, input_shape=(30,1)))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# ------------------- Train Model -------------------
checkpoint = ModelCheckpoint("drowsiness_lstm.h5", save_best_only=True, monitor="loss")
model.fit(X, y, epochs=10, batch_size=32, callbacks=[checkpoint])

print("LSTM model saved as drowsiness_lstm.h5")
