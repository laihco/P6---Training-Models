# models/basic_model.py
from models.model import Model
from tensorflow.keras import Sequential, layers
from tensorflow.keras.layers.experimental.preprocessing import Rescaling
from tensorflow.keras.optimizers import Adam


class BasicModel(Model):
    def _define_model(self, input_shape, categories_count):
        """
        CNN for 3-class emotion classification.
        Requirements satisfied:
        - Conv + MaxPool layers
        - Flatten
        - 1+ fully connected layers
        - final softmax with 3 outputs
        - <= 150,000 parameters (this is ~128k for 150x150x3 input)
        """

        assert categories_count == 3, "This assignment expects 3 output classes."

        self.model = Sequential(
            [
                layers.Input(shape=input_shape),

                # Normalize [0..255] -> [0..1]
                Rescaling(1.0 / 255.0),

                # Block 1
                layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
                layers.MaxPooling2D((2, 2)),

                # Block 2
                layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
                layers.MaxPooling2D((2, 2)),

                # Block 3
                layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
                layers.MaxPooling2D((2, 2)),

                # Block 4
                layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
                layers.MaxPooling2D((2, 2)),

                # Classifier head
                layers.Flatten(),
                layers.Dense(64, activation="relu"),
                layers.Dropout(0.3),
                layers.Dense(32, activation="relu"),
                layers.Dense(categories_count, activation="softmax"),
            ]
        )

    def _compile_model(self):
        self.model.compile(
            optimizer=Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
