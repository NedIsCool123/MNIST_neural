import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

train_images = train_images / 255
test_images = test_images / 255



model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28,28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(train_images, train_labels, epochs=5)

#-----------------------------------------

index = 8
predictions = model.predict(test_images)

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(test_images[index], cmap='gray')
plt.title(f"True: {test_labels[index]}")
plt.axis('off')

plt.subplot(1,2,2)
plt.bar(range(10), predictions[index])
plt.xticks(range(10))
plt.title(f"Pred: {np.argmax(predictions[index])}")
plt.xlabel("Digit")
plt.ylabel("Confidence")

plt.tight_layout()
plt.show()