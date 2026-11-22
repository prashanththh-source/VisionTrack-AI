import streamlit as st
import cv2
from ultralytics import YOLO
from collections import Counter

# Page configuration
st.set_page_config(
    page_title="VisionTrack AI",
    page_icon="🎯",
    layout="wide"
)

st.title("VisionTrack AI")
st.caption("Real-Time Object Detection System")

# Sidebar
st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.35,
    step=0.05
)

# Load model
@st.cache_resource
def load_model():
    return YOLO("yolo26n.pt")

model = load_model()

st.success("YOLO model loaded successfully")

st.write("Select an image to begin object detection.")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    file_bytes = uploaded_file.read()

    image = cv2.imdecode(
        __import__("numpy").frombuffer(file_bytes, dtype="uint8"),
        cv2.IMREAD_COLOR
    )

    results = model.predict(
        image,
        conf=confidence,
        device=0,
        verbose=False
    )

    annotated_image = results[0].plot()

    # Convert BGR to RGB
    annotated_image = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    detections = results[0].boxes

    counts = Counter(
        model.names[int(box.cls[0])]
        for box in detections
    )

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            caption="Original Image",
            use_container_width=True
        )

    with col2:
        st.image(
            annotated_image,
            caption="Detection Results",
            use_container_width=True
        )

    st.subheader("Detection Statistics")

    st.metric("Total Objects Detected", len(detections))

    if counts:
        st.write("Object-wise Count")

        for name, count in counts.items():
            st.write(f"**{name}:** {count}")
    else:
        st.info("No objects detected.")


try:
    results = model.predict(
        image,
        conf=confidence,
        device=0,
        verbose=False
    )

    st.success("Detection completed successfully")

except Exception as error:
    st.error(f"Detection failed: {error}")
