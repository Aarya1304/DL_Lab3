import tensorflow as tf

# ==========================
# Hyperparameters
# ==========================
BATCH_SIZE = 128
EPOCHS = 3
LEARNING_RATE = 1e-3
NUM_CLASSES = 10
USE_CIFAR10 = False  # set to True to use CIFAR-10 instead of Fashion-MNIST


# ==========================
# Data loading
# ==========================
def load_dataset(batch_size=BATCH_SIZE):
    if USE_CIFAR10:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    else:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        x_train = x_train[..., tf.newaxis]
        x_test = x_test[..., tf.newaxis]

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    y_train = y_train.reshape(-1)
    y_test = y_test.reshape(-1)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=10000)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    input_shape = x_train.shape[1:]
    return train_ds, test_ds, input_shape


# ==========================
# Custom Normalization Functions
# ==========================
def BatchNorm(x, gamma, beta, eps=1e-5, training=True):
    axes = list(range(len(x.shape) - 1))
    mean = tf.reduce_mean(x, axis=axes, keepdims=True)
    var = tf.reduce_mean(tf.square(x - mean), axis=axes, keepdims=True)

    x_hat = (x - mean) / tf.sqrt(var + eps)

    broadcast_shape = [1] * (len(x.shape) - 1) + [-1]
    gamma_b = tf.reshape(gamma, broadcast_shape)
    beta_b = tf.reshape(beta, broadcast_shape)

    return gamma_b * x_hat + beta_b


def LayerNorm(x, gamma, beta, eps=1e-5):
    mean = tf.reduce_mean(x, axis=-1, keepdims=True)
    var = tf.reduce_mean(tf.square(x - mean), axis=-1, keepdims=True)
    x_hat = (x - mean) / tf.sqrt(var + eps)

    broadcast_shape = [1] * (len(x.shape) - 1) + [-1]
    gamma_b = tf.reshape(gamma, broadcast_shape)
    beta_b = tf.reshape(beta, broadcast_shape)

    return gamma_b * x_hat + beta_b


def WeightNorm(v, g, eps=1e-6):
    axes = list(range(len(v.shape) - 1))
    v_norm = tf.sqrt(tf.reduce_sum(tf.square(v), axis=axes, keepdims=True) + eps)
    v_unit = v / v_norm

    g_reshaped = tf.reshape(g, [1] * (len(v.shape) - 1) + [-1])
    w = v_unit * g_reshaped
    return w


# ==========================
# Custom Normalization Layers
# ==========================
class MyBatchNormLayer(tf.keras.layers.Layer):
    def __init__(self, eps=1e-5, **kwargs):
        super(MyBatchNormLayer, self).__init__(**kwargs)
        self.eps = eps

    def build(self, input_shape):
        channels = input_shape[-1]
        self.gamma = self.add_weight(
            name="gamma",
            shape=(channels,),
            initializer=tf.ones_initializer(),
            trainable=True,
        )
        self.beta = self.add_weight(
            name="beta",
            shape=(channels,),
            initializer=tf.zeros_initializer(),
            trainable=True,
        )

    def call(self, x, training=True):
        return BatchNorm(x, self.gamma, self.beta, eps=self.eps, training=training)


class MyLayerNormLayer(tf.keras.layers.Layer):
    def __init__(self, eps=1e-5, **kwargs):
        super(MyLayerNormLayer, self).__init__(**kwargs)
        self.eps = eps

    def build(self, input_shape):
        channels = input_shape[-1]
        self.gamma = self.add_weight(
            name="gamma",
            shape=(channels,),
            initializer=tf.ones_initializer(),
            trainable=True,
        )
        self.beta = self.add_weight(
            name="beta",
            shape=(channels,),
            initializer=tf.zeros_initializer(),
            trainable=True,
        )

    def call(self, x):
        return LayerNorm(x, self.gamma, self.beta, eps=self.eps)


class WeightNormConv2D(tf.keras.layers.Layer):
    def __init__(self, filters, kernel_size, strides=1, padding="SAME", **kwargs):
        super(WeightNormConv2D, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size, kernel_size)
        self.strides = [1, strides, strides, 1]
        self.padding = padding

    def build(self, input_shape):
        in_channels = input_shape[-1]
        kh, kw = self.kernel_size

        self.v = self.add_weight(
            name="v",
            shape=(kh, kw, in_channels, self.filters),
            initializer=tf.keras.initializers.GlorotUniform(),
            trainable=True,
        )

        self.g = self.add_weight(
            name="g",
            shape=(self.filters,),
            initializer=tf.ones_initializer(),
            trainable=True,
        )

        self.bias = self.add_weight(
            name="bias",
            shape=(self.filters,),
            initializer=tf.zeros_initializer(),
            trainable=True,
        )

    def call(self, x):
        w = WeightNorm(self.v, self.g)
        x = tf.nn.conv2d(x, w, strides=self.strides, padding=self.padding)
        x = tf.nn.bias_add(x, self.bias)
        return x


# ==========================
# CNN Model with switchable normalization
# ==========================
class SimpleCNN(tf.keras.Model):
    def __init__(self, input_shape, norm_type="none"):
        super(SimpleCNN, self).__init__()
        self.norm_type = norm_type

        if norm_type == "weight":
            self.conv1 = WeightNormConv2D(32, 3)
            self.conv2 = WeightNormConv2D(64, 3)
        else:
            self.conv1 = tf.keras.layers.Conv2D(32, 3, padding="same")
            self.conv2 = tf.keras.layers.Conv2D(64, 3, padding="same")

        self.pool = tf.keras.layers.MaxPool2D(pool_size=(2, 2))
        self.flatten = tf.keras.layers.Flatten()
        self.fc = tf.keras.layers.Dense(128, activation="relu")
        self.out_layer = tf.keras.layers.Dense(NUM_CLASSES)

        # ========== SWITCH-STYLE NORMALIZATION SELECTION ==========
        norm_switch = {
            "batch": (MyBatchNormLayer(), MyBatchNormLayer()),
            "layer": (MyLayerNormLayer(), MyLayerNormLayer()),
            "none": (None, None),
            "weight": (None, None),
        }

        self.norm1, self.norm2 = norm_switch.get(norm_type, (None, None))
        # ==========================================================

        dummy = tf.zeros((1,) + input_shape)
        _ = self.call(dummy, training=True)

    def call(self, x, training=True):
        x = self.conv1(x)
        if self.norm_type == "batch" and self.norm1 is not None:
            x = self.norm1(x, training=training)
        elif self.norm_type == "layer" and self.norm1 is not None:
            x = self.norm1(x)
        x = tf.nn.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        if self.norm_type == "batch" and self.norm2 is not None:
            x = self.norm2(x, training=training)
        elif self.norm_type == "layer" and self.norm2 is not None:
            x = self.norm2(x)
        x = tf.nn.relu(x)
        x = self.pool(x)

        x = self.flatten(x)
        x = self.fc(x)
        logits = self.out_layer(x)
        return logits


# ==========================
# Training utilities
# ==========================
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)


def compute_loss(logits, labels):
    return loss_fn(labels, logits)


def compute_accuracy(logits, labels):
    preds = tf.argmax(logits, axis=-1, output_type=tf.int32)
    labels = tf.cast(labels, tf.int32)
    correct = tf.cast(tf.equal(preds, labels), tf.float32)
    return tf.reduce_mean(correct)


def train_one_model(norm_type, train_ds, test_ds, input_shape, epochs=EPOCHS):
    print("\n==============================")
    print(f"Training model with norm_type = {norm_type}")
    print("==============================")

    model = SimpleCNN(input_shape, norm_type=norm_type)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    for epoch in range(1, epochs + 1):
        train_loss = 0.0
        train_acc = 0.0
        num_batches = 0

        # ---------------- TRAINING LOOP ----------------
        # This loop goes over each batch once.
        # Think of it like: “while batches are available, keep training”.
        for x_batch, y_batch in train_ds:

            # Tape watches operations so we can compute gradients later
            with tf.GradientTape() as tape:
                logits = model(x_batch, training=True)
                loss = compute_loss(logits, y_batch)

            # Compute gradients
            grads = tape.gradient(loss, model.trainable_variables)

            # Update model parameters
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

            # Compute accuracy for this batch
            acc = compute_accuracy(logits, y_batch)

            train_loss += float(loss.numpy())
            train_acc += float(acc.numpy())
            num_batches += 1

        train_loss /= num_batches
        train_acc /= num_batches

        # ---------------- EVALUATION LOOP ----------------
        test_loss = 0.0
        test_acc = 0.0
        num_test_batches = 0

        for x_batch, y_batch in test_ds:
            logits = model(x_batch, training=False)
            loss = compute_loss(logits, y_batch)
            acc = compute_accuracy(logits, y_batch)

            test_loss += float(loss.numpy())
            test_acc += float(acc.numpy())
            num_test_batches += 1

        test_loss /= num_test_batches
        test_acc /= num_test_batches

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}"
        )

    return model, test_acc


# ==========================
# Comparison with TF Norm Layers
# ==========================
def compare_custom_and_tf_batchnorm():
    print("\nComparing custom BatchNorm with tf.keras.layers.BatchNormalization")
    x = tf.random.normal([32, 8, 8, 4])
    channels = x.shape[-1]

    gamma = tf.ones([channels])
    beta = tf.zeros([channels])
    eps = 1e-5

    y_custom = BatchNorm(x, gamma, beta, eps=eps, training=True)

    tf_bn = tf.keras.layers.BatchNormalization(axis=-1, epsilon=eps, center=True, scale=True)
    _ = tf_bn(x, training=True)
    tf_bn.gamma.assign(gamma)
    tf_bn.beta.assign(beta)
    y_tf = tf_bn(x, training=True)

    diff = tf.reduce_max(tf.abs(y_custom - y_tf))
    print("Max absolute difference (BatchNorm):", float(diff.numpy()))


def compare_custom_and_tf_layernorm():
    print("\nComparing custom LayerNorm with tf.keras.layers.LayerNormalization")
    x = tf.random.normal([32, 8, 8, 4])
    channels = x.shape[-1]

    gamma = tf.ones([channels])
    beta = tf.zeros([channels])
    eps = 1e-5

    y_custom = LayerNorm(x, gamma, beta, eps=eps)

    tf_ln = tf.keras.layers.LayerNormalization(axis=-1, epsilon=eps, center=True, scale=True)
    _ = tf_ln(x)
    tf_ln.gamma.assign(gamma)
    tf_ln.beta.assign(beta)
    y_tf = tf_ln(x)

    diff = tf.reduce_max(tf.abs(y_custom - y_tf))
    print("Max absolute difference (LayerNorm):", float(diff.numpy()))


# ==========================
# Main
# ==========================
def main():
    train_ds, test_ds, input_shape = load_dataset()
    print("Input shape:", input_shape)

    results = {}

    model_none, acc_none = train_one_model("none", train_ds, test_ds, input_shape)
    results["none"] = acc_none

    model_bn, acc_bn = train_one_model("batch", train_ds, test_ds, input_shape)
    results["batch"] = acc_bn

    model_ln, acc_ln = train_one_model("layer", train_ds, test_ds, input_shape)
    results["layer"] = acc_ln

    model_wn, acc_wn = train_one_model("weight", train_ds, test_ds, input_shape)
    results["weight"] = acc_wn

    print("\nFinal test accuracies:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    compare_custom_and_tf_batchnorm()
    compare_custom_and_tf_layernorm()


if __name__ == "__main__":
    main()
