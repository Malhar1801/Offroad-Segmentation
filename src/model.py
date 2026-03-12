import segmentation_models_pytorch as smp

def get_model():

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        classes=6,
        activation=None
    )

    return model