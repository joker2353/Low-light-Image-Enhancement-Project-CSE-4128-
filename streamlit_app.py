import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import tempfile
import os
from complete_pipeline import (
    stage1_enhancement,
    stage2_simple_enhancement,
    complete_enhancement_pipeline
)
from scipy.fftpack import fft2, ifft2, fftshift


st.set_page_config(
    page_title="🎨 Image Enhancement Pipeline",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

def process_complete_pipeline(image, params):
    
    try:
        # Save input image temporarily
        temp_dir = tempfile.mkdtemp()
        input_path = os.path.join(temp_dir, "input.png")
        
        # Convert PIL to numpy array
        image_array = np.array(image)
        cv2.imwrite(input_path, cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR))
        
        # Run complete pipeline
        final_enhanced, stage1_enhanced, stage2_enhanced, metrics = complete_enhancement_pipeline(
            image_path=input_path,
            output_path=os.path.join(temp_dir, "output.png"),
            sigma=params['fft_sigma'],
            block_size=params['block_size'],
            epsilon=params['epsilon'],
            gamma_factor=params['gamma_factor'],
            min_illumination=params['min_illumination'],
            blur_kernel=params['blur_kernel'],
            blur_sigma=params['blur_sigma'],
            sharpen_strength=params['sharpen_strength'],
            save_intermediate=True,
            show_visualization=False
        )
        
        # Clean up
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
        
        return final_enhanced, stage1_enhanced, stage2_enhanced, metrics, image_array
        
    except Exception as e:
        st.error(f"Error processing pipeline: {e}")
        return None, None, None, None, None

def calculate_metrics(original, enhanced):
    """
    Calculate enhancement metrics
    """
    # Ensure both are float32 in [0, 1]
    if original.max() > 1.0:
        original = original.astype(np.float32) / 255.0
    if enhanced.max() > 1.0:
        enhanced = enhanced.astype(np.float32) / 255.0
    
    metrics = {}
    
    # 1. Mean Squared Error (MSE)
    mse = np.mean((original - enhanced) ** 2)
    metrics['mse'] = mse
    
    # 2. Peak Signal-to-Noise Ratio (PSNR)
    if mse > 0:
        psnr = 20 * np.log10(1.0 / np.sqrt(mse))
        metrics['psnr'] = psnr
    else:
        metrics['psnr'] = float('inf')
    
    # 3. Contrast improvement
    original_std = np.std(original)
    enhanced_std = np.std(enhanced)
    contrast_improvement = enhanced_std / (original_std + 1e-6)
    metrics['contrast_improvement'] = contrast_improvement
    
    # 4. Brightness change
    original_mean = np.mean(original)
    enhanced_mean = np.mean(enhanced)
    brightness_change = enhanced_mean - original_mean
    metrics['brightness_change'] = brightness_change
    
    return metrics

def compute_step_by_step(image_array, step, params):
    """
    Compute individual processing steps
    Returns: (result_image, is_color, metrics)
    """
    original_float = image_array.astype(np.float32) / 255.0
    
    try:
        # Step 1: Build Illumination Map
        if step == 1:
            illumination = np.max(original_float, axis=2)
            result = (illumination * 255).astype(np.uint8)
            metrics = calculate_metrics(original_float, np.stack([illumination]*3, axis=2))
            return result, False, metrics
        
        # Step 2: Recover Reflectance
        elif step == 2:
            illumination = np.max(original_float, axis=2)
            F = fft2(illumination)
            rows, cols = illumination.shape
            crow, ccol = rows // 2, cols // 2
            u = np.arange(rows)
            v = np.arange(cols)
            u, v = np.meshgrid(u, v, indexing='ij')
            u = u - crow
            v = v - ccol
            D = np.sqrt(u**2 + v**2)
            H = np.exp(-(D**2) / (2 * params['fft_sigma']**2))
            H_shifted = fftshift(H)
            F_filtered = F * H_shifted
            L_smooth = np.abs(ifft2(F_filtered))
            L_smooth = np.clip(L_smooth, params['min_illumination'], 1.0)
            
            R = np.zeros_like(original_float)
            for c in range(3):
                R[..., c] = original_float[..., c] / (L_smooth + params['epsilon'])
            R = np.clip(R, 0, 1)
            result = (R * 255).astype(np.uint8)
            metrics = calculate_metrics(original_float, R)
            return result, True, metrics
        
        # Step 3: Gaussian Low Pass Filter
        elif step == 3:
            illumination = np.max(original_float, axis=2)
            F = fft2(illumination)
            rows, cols = illumination.shape
            crow, ccol = rows // 2, cols // 2
            u = np.arange(rows)
            v = np.arange(cols)
            u, v = np.meshgrid(u, v, indexing='ij')
            u = u - crow
            v = v - ccol
            D = np.sqrt(u**2 + v**2)
            H = np.exp(-(D**2) / (2 * params['fft_sigma']**2))
            H_shifted = fftshift(H)
            F_filtered = F * H_shifted
            L_smooth = np.abs(ifft2(F_filtered))
            L_smooth = np.clip(L_smooth, params['min_illumination'], 1.0)
            result = (L_smooth * 255).astype(np.uint8)
            metrics = calculate_metrics(original_float, np.stack([L_smooth]*3, axis=2))
            return result, False, metrics
        
        # Step 4: Denoise using FFT
        elif step == 4:
            illumination = np.max(original_float, axis=2)
            F = fft2(illumination)
            rows, cols = illumination.shape
            crow, ccol = rows // 2, cols // 2
            u = np.arange(rows)
            v = np.arange(cols)
            u, v = np.meshgrid(u, v, indexing='ij')
            u = u - crow
            v = v - ccol
            D = np.sqrt(u**2 + v**2)
            H = np.exp(-(D**2) / (2 * params['fft_sigma']**2))
            H_shifted = fftshift(H)
            F_filtered = F * H_shifted
            L_smooth = np.abs(ifft2(F_filtered))
            L_smooth = np.clip(L_smooth, params['min_illumination'], 1.0)
            result = (L_smooth * 255).astype(np.uint8)
            metrics = calculate_metrics(original_float, np.stack([L_smooth]*3, axis=2))
            return result, False, metrics
        
        # Step 5: Adaptive Gamma Transform
        elif step == 5:
            illumination = np.max(original_float, axis=2)
            F = fft2(illumination)
            rows, cols = illumination.shape
            crow, ccol = rows // 2, cols // 2
            u = np.arange(rows)
            v = np.arange(cols)
            u, v = np.meshgrid(u, v, indexing='ij')
            u = u - crow
            v = v - ccol
            D = np.sqrt(u**2 + v**2)
            H = np.exp(-(D**2) / (2 * params['fft_sigma']**2))
            H_shifted = fftshift(H)
            F_filtered = F * H_shifted
            L_smooth = np.abs(ifft2(F_filtered))
            L_smooth = np.clip(L_smooth, params['min_illumination'], 1.0)
            
            R = np.zeros_like(original_float)
            for c in range(3):
                R[..., c] = original_float[..., c] / (L_smooth + params['epsilon'])
            R = np.clip(R, 0, 1)
            
            gamma_corrected = np.zeros_like(original_float)
            L_max = L_smooth.max()
            
            for i in range(0, original_float.shape[0], params['block_size']):
                for j in range(0, original_float.shape[1], params['block_size']):
                    i_end = min(i + params['block_size'], original_float.shape[0])
                    j_end = min(j + params['block_size'], original_float.shape[1])
                    
                    L_block = L_smooth[i:i_end, j:j_end]
                    mu_r = np.mean(L_block)
                    gamma = 1.0 + params['gamma_factor'] * (1.0 - mu_r / L_max)
                    
                    for c in range(3):
                        gamma_corrected[i:i_end, j:j_end, c] = np.power(R[i:i_end, j:j_end, c], gamma)
            
            gamma_corrected = np.clip(gamma_corrected, 0, 1)
            result = (gamma_corrected * 255).astype(np.uint8)
            metrics = calculate_metrics(original_float, gamma_corrected)
            return result, True, metrics
        
        # Step 6: Gaussian Blur (applies to Stage 1 output)
        elif step == 6:
            # First, run Stage 1 to get the gamma-corrected output
            illumination = np.max(original_float, axis=2)
            F = fft2(illumination)
            rows, cols = illumination.shape
            crow, ccol = rows // 2, cols // 2
            u = np.arange(rows)
            v = np.arange(cols)
            u, v = np.meshgrid(u, v, indexing='ij')
            u = u - crow
            v = v - ccol
            D = np.sqrt(u**2 + v**2)
            H = np.exp(-(D**2) / (2 * params['fft_sigma']**2))
            H_shifted = fftshift(H)
            F_filtered = F * H_shifted
            L_smooth = np.abs(ifft2(F_filtered))
            L_smooth = np.clip(L_smooth, params['min_illumination'], 1.0)
            
            R = np.zeros_like(original_float)
            for c in range(3):
                R[..., c] = original_float[..., c] / (L_smooth + params['epsilon'])
            R = np.clip(R, 0, 1)
            
            gamma_corrected = np.zeros_like(original_float)
            L_max = L_smooth.max()
            
            for i in range(0, original_float.shape[0], params['block_size']):
                for j in range(0, original_float.shape[1], params['block_size']):
                    i_end = min(i + params['block_size'], original_float.shape[0])
                    j_end = min(j + params['block_size'], original_float.shape[1])
                    
                    L_block = L_smooth[i:i_end, j:j_end]
                    mu_r = np.mean(L_block)
                    gamma = 1.0 + params['gamma_factor'] * (1.0 - mu_r / L_max)
                    
                    for c in range(3):
                        gamma_corrected[i:i_end, j:j_end, c] = np.power(R[i:i_end, j:j_end, c], gamma)
            
            gamma_corrected = np.clip(gamma_corrected, 0, 1)
            
            # Now apply Gaussian blur to Stage 1 output
            blurred = cv2.GaussianBlur(gamma_corrected, (params['blur_kernel'], params['blur_kernel']), params['blur_sigma'])
            result = (blurred * 255).astype(np.uint8)
            metrics = calculate_metrics(original_float, blurred)
            return result, True, metrics
        
        # Step 7: Unsharp Masking (applies to Stage 1 output)
        elif step == 7:
            # First, run Stage 1 to get the gamma-corrected output
            illumination = np.max(original_float, axis=2)
            F = fft2(illumination)
            rows, cols = illumination.shape
            crow, ccol = rows // 2, cols // 2
            u = np.arange(rows)
            v = np.arange(cols)
            u, v = np.meshgrid(u, v, indexing='ij')
            u = u - crow
            v = v - ccol
            D = np.sqrt(u**2 + v**2)
            H = np.exp(-(D**2) / (2 * params['fft_sigma']**2))
            H_shifted = fftshift(H)
            F_filtered = F * H_shifted
            L_smooth = np.abs(ifft2(F_filtered))
            L_smooth = np.clip(L_smooth, params['min_illumination'], 1.0)
            
            R = np.zeros_like(original_float)
            for c in range(3):
                R[..., c] = original_float[..., c] / (L_smooth + params['epsilon'])
            R = np.clip(R, 0, 1)
            
            gamma_corrected = np.zeros_like(original_float)
            L_max = L_smooth.max()
            
            for i in range(0, original_float.shape[0], params['block_size']):
                for j in range(0, original_float.shape[1], params['block_size']):
                    i_end = min(i + params['block_size'], original_float.shape[0])
                    j_end = min(j + params['block_size'], original_float.shape[1])
                    
                    L_block = L_smooth[i:i_end, j:j_end]
                    mu_r = np.mean(L_block)
                    gamma = 1.0 + params['gamma_factor'] * (1.0 - mu_r / L_max)
                    
                    for c in range(3):
                        gamma_corrected[i:i_end, j:j_end, c] = np.power(R[i:i_end, j:j_end, c], gamma)
            
            gamma_corrected = np.clip(gamma_corrected, 0, 1)
            
            # Now apply Gaussian blur and unsharp masking to Stage 1 output
            blurred = cv2.GaussianBlur(gamma_corrected, (params['blur_kernel'], params['blur_kernel']), params['blur_sigma'])
            unsharp_mask = gamma_corrected - blurred
            unsharp_enhanced = gamma_corrected + params['sharpen_strength'] * unsharp_mask
            unsharp_enhanced = np.clip(unsharp_enhanced, 0, 1)
            result = (unsharp_enhanced * 255).astype(np.uint8)
            metrics = calculate_metrics(original_float, unsharp_enhanced)
            return result, True, metrics
        
        # Step 8: Final Output
        elif step == 8:
            temp_dir = tempfile.mkdtemp()
            input_path = os.path.join(temp_dir, "input.png")
            cv2.imwrite(input_path, cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR))
            
            final_enhanced, _, _, _ = complete_enhancement_pipeline(
                image_path=input_path,
                output_path=os.path.join(temp_dir, "output.png"),
                sigma=params['fft_sigma'],
                block_size=params['block_size'],
                epsilon=params['epsilon'],
                gamma_factor=params['gamma_factor'],
                min_illumination=params['min_illumination'],
                blur_kernel=params['blur_kernel'],
                blur_sigma=params['blur_sigma'],
                sharpen_strength=params['sharpen_strength'],
                save_intermediate=True,
                show_visualization=False
            )
            
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
            
            result = (final_enhanced * 255).astype(np.uint8)
            metrics = calculate_metrics(original_float, final_enhanced)
            return result, True, metrics
        
    except Exception as e:
        st.error(f"Error in step {step}: {e}")
        return None, False, None

# Main app
def main():
    st.title("🎨 Low-Light Image Enhancement Pipeline")
    st.markdown("**Complete Pipeline**: Stage 1 (Illumination + FFT + Adaptive Gamma) → Stage 2 (Gaussian Blur + Unsharp Masking)")
    
    # Sidebar for input and controls
    with st.sidebar:
        st.header("📸 Upload Image")
        uploaded_file = st.file_uploader("Choose a low-light image", type=['jpg', 'jpeg', 'png'])
        
        st.header("🔧 Processing Mode")
        processing_mode = st.radio(
            "Select Mode:",
            ["🚀 Complete Pipeline", "🔧 Step-by-Step Processing"]
        )
        
        # Parameters
        st.header("⚙️ Parameters")
        
        if processing_mode == "🚀 Complete Pipeline":
            st.subheader("Stage 1 Parameters")
            fft_sigma = st.slider("FFT Sigma", 10, 50, 30, 5)
            block_size = st.slider("Block Size", 4, 16, 8, 2)
            gamma_factor = st.slider("Gamma Factor", 0.3, 0.8, 0.5, 0.05)
            epsilon = st.slider("Epsilon", 0.01, 0.1, 0.05, 0.01)
            min_illumination = st.slider("Min Illumination", 0.01, 0.1, 0.05, 0.01)
            
            st.subheader("Stage 2 Parameters")
            blur_kernel = st.slider("Blur Kernel", 3, 15, 5, 2)
            blur_sigma = st.slider("Blur Sigma", 0.5, 3.0, 1.0, 0.1)
            sharpen_strength = st.slider("Sharpen Strength", 0.5, 3.0, 1.5, 0.1)
            
            process_btn = st.button("🚀 PROCESS COMPLETE PIPELINE", type="primary", use_container_width=True)
        
        else:  # Step-by-Step
            # Initialize step number in session state
            if 'current_step' not in st.session_state:
                st.session_state.current_step = 1
            
            step_number = st.slider("Processing Step", 1, 8, st.session_state.current_step, 1, key="step_slider")
            
            step_descriptions = {
                1: "Step 1: Build Illumination Map - No parameters needed",
                2: "Step 2: Recover Reflectance",
                3: "Step 3: Gaussian Low Pass Filter (FFT)",
                4: "Step 4: Denoise using FFT",
                5: "Step 5: Adaptive Gamma Transform",
                6: "Step 6: Gaussian Blur (Stage 2)",
                7: "Step 7: Unsharp Filter (Stage 2)",
                8: "Step 8: Final Output - Uses all parameters"
            }
            st.info(step_descriptions[step_number])
            
            # Step-specific parameters
            # Initialize all parameters with defaults
            fft_sigma = 30
            gamma_factor = 0.5
            block_size = 8
            epsilon = 0.05
            min_illumination = 0.05
            blur_kernel = 5
            blur_sigma = 1.0
            sharpen_strength = 1.5
            
            # Show only relevant parameters based on step
            if step_number == 1:
                st.info("ℹ️ This step requires no parameters. It extracts the maximum channel values.")
            
            elif step_number in [2, 3, 4]:
                fft_sigma = st.slider("FFT Sigma", 10, 50, 30, 5, help="Controls illumination smoothing")
            
            elif step_number == 5:
                fft_sigma = st.slider("FFT Sigma", 10, 50, 30, 5, help="Controls illumination smoothing")
                gamma_factor = st.slider("Gamma Factor", 0.3, 0.8, 0.5, 0.05, help="Controls adaptive gamma correction")
                block_size = st.slider("Block Size", 4, 16, 8, 2, help="Controls region-wise processing")
            
            elif step_number == 6:
                blur_kernel = st.slider("Blur Kernel", 3, 15, 5, 2, help="Gaussian blur kernel size")
                blur_sigma = st.slider("Blur Sigma", 0.5, 3.0, 1.0, 0.1, help="Gaussian blur sigma")
            
            elif step_number == 7:
                blur_kernel = st.slider("Blur Kernel", 3, 15, 5, 2, help="Gaussian blur kernel size")
                blur_sigma = st.slider("Blur Sigma", 0.5, 3.0, 1.0, 0.1, help="Gaussian blur sigma")
                sharpen_strength = st.slider("Sharpen Strength", 0.5, 3.0, 1.5, 0.1, help="Unsharp masking strength")
            
            elif step_number == 8:
                st.info("ℹ️ Final step uses all parameters with default values.")
            
            process_btn = st.button("🔧 PROCESS CURRENT STEP", type="primary", use_container_width=True)
    
    # Main content area
    if uploaded_file is not None:
        # Load image
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        # Store parameters
        params = {
            'fft_sigma': fft_sigma,
            'block_size': block_size,
            'gamma_factor': gamma_factor,
            'epsilon': epsilon,
            'min_illumination': min_illumination,
            'blur_kernel': blur_kernel,
            'blur_sigma': blur_sigma,
            'sharpen_strength': sharpen_strength
        }
        
        # Processing
        if process_btn or 'processed_results' in st.session_state:
            if process_btn:
                with st.spinner("Processing..."):
                    if processing_mode == "🚀 Complete Pipeline":
                        final_enhanced, stage1_enhanced, stage2_enhanced, metrics, original = process_complete_pipeline(image, params)
                        
                        if final_enhanced is not None:
                            st.session_state['processed_results'] = {
                                'mode': 'complete',
                                'final': final_enhanced,
                                'stage1': stage1_enhanced,
                                'stage2': stage2_enhanced,
                                'metrics': metrics,
                                'original': original,
                                'params': params
                            }
                    else:  # Step-by-Step
                        result, is_color, metrics = compute_step_by_step(image_array, step_number, params)
                        
                        if result is not None:
                            st.session_state['processed_results'] = {
                                'mode': 'step',
                                'step': step_number,
                                'result': result,
                                'is_color': is_color,
                                'original': image_array,
                                'metrics': metrics
                            }
                            
                            # Auto-advance to next step (but don't go beyond step 8)
                            if step_number < 8:
                                st.session_state.current_step = step_number + 1
                                st.rerun()
                            else:
                                st.session_state.current_step = 8
            
            # Display results based on mode
            if 'processed_results' in st.session_state:
                results = st.session_state['processed_results']
                
                if results['mode'] == 'complete':
                    # Create tabs
                    tab1, tab2, tab3 = st.tabs(["📸 Before/After", "🔍 All Stages", "📊 Stage Results"])
                    
                    # Tab 1: Before/After
                    with tab1:
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("Original")
                            st.image(results['original'], width=500)
                        with col2:
                            st.subheader("Enhanced")
                            st.image((results['final'] * 255).astype(np.uint8), width=500)
                    
                    # Tab 2: All Stages
                    with tab2:
                        st.subheader("Complete Processing Pipeline - All 8 Steps")
                        
                        # Compute all intermediate steps
                        original_float = results['original'].astype(np.float32) / 255.0
                        
                        # Step 1: Illumination
                        illumination = np.max(original_float, axis=2)
                        
                        # Step 2: Reflectance
                        F = fft2(illumination)
                        rows, cols = illumination.shape
                        crow, ccol = rows // 2, cols // 2
                        u = np.arange(rows)
                        v = np.arange(cols)
                        u, v = np.meshgrid(u, v, indexing='ij')
                        u = u - crow
                        v = v - ccol
                        D = np.sqrt(u**2 + v**2)
                        H = np.exp(-(D**2) / (2 * results['params']['fft_sigma']**2))
                        H_shifted = fftshift(H)
                        F_filtered = F * H_shifted
                        L_smooth = np.abs(ifft2(F_filtered))
                        L_smooth = np.clip(L_smooth, results['params']['min_illumination'], 1.0)
                        
                        R = np.zeros_like(original_float)
                        for c in range(3):
                            R[..., c] = original_float[..., c] / (L_smooth + results['params']['epsilon'])
                        R = np.clip(R, 0, 1)
                        
                        # Step 5: Gamma
                        gamma_corrected = np.zeros_like(original_float)
                        L_max = L_smooth.max()
                        bs = results['params']['block_size']
                        gf = results['params']['gamma_factor']
                        
                        for i in range(0, original_float.shape[0], bs):
                            for j in range(0, original_float.shape[1], bs):
                                i_end = min(i + bs, original_float.shape[0])
                                j_end = min(j + bs, original_float.shape[1])
                                L_block = L_smooth[i:i_end, j:j_end]
                                mu_r = np.mean(L_block)
                                gamma = 1.0 + gf * (1.0 - mu_r / L_max)
                                for c in range(3):
                                    gamma_corrected[i:i_end, j:j_end, c] = np.power(R[i:i_end, j:j_end, c], gamma)
                        gamma_corrected = np.clip(gamma_corrected, 0, 1)
                        
                        # Step 6: Blur
                        blurred = cv2.GaussianBlur(results['stage1'], (results['params']['blur_kernel'], results['params']['blur_kernel']), results['params']['blur_sigma'])
                        
                        # Step 7: Unsharp
                        unsharp_mask = results['stage1'] - blurred
                        unsharp = results['stage1'] + results['params']['sharpen_strength'] * unsharp_mask
                        unsharp = np.clip(unsharp, 0, 1)
                        
                        # Display all steps
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.image((illumination * 255).astype(np.uint8), caption="Step 1: Illumination Map", width=250)
                        with col2:
                            st.image((R * 255).astype(np.uint8), caption="Step 2: Reflectance Recovery", width=250)
                        with col3:
                            st.image((L_smooth * 255).astype(np.uint8), caption="Step 3: FFT Smoothing", width=250)
                        with col4:
                            st.image((L_smooth * 255).astype(np.uint8), caption="Step 4: FFT Denoising", width=250)
                        
                        col5, col6, col7, col8 = st.columns(4)
                        with col5:
                            st.image((gamma_corrected * 255).astype(np.uint8), caption="Step 5: Adaptive Gamma", width=250)
                        with col6:
                            st.image((blurred * 255).astype(np.uint8), caption="Step 6: Gaussian Blur", width=250)
                        with col7:
                            st.image((unsharp * 255).astype(np.uint8), caption="Step 7: Unsharp Masking", width=250)
                        with col8:
                            st.image((results['final'] * 255).astype(np.uint8), caption="Step 8: Final Output", width=250)
                    
                    # Tab 3: Stage Results
                    with tab3:
                        st.subheader("Stage 1 and Stage 2 Results")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.image((results['stage1'] * 255).astype(np.uint8), 
                                   caption="Stage 1: Illumination + FFT + Adaptive Gamma", 
                                   width=500)
                        with col2:
                            st.image((results['stage2'] * 255).astype(np.uint8), 
                                   caption="Stage 2: Gaussian Blur + Unsharp Masking", 
                                   width=500)
                        
                        # Display metrics
                        st.subheader("📊 Enhancement Metrics")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("PSNR", f"{results['metrics']['psnr']:.2f} dB")
                        with col2:
                            st.metric("Contrast", f"{results['metrics']['contrast_improvement']:.2f}x")
                        with col3:
                            st.metric("Brightness", f"{results['metrics']['brightness_change']:+.3f}")
                        with col4:
                            st.metric("MSE", f"{results['metrics']['mse']:.6f}")
                
                else:  # Step-by-Step mode
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("Original")
                        st.image(results['original'], width=500)
                    with col2:
                        st.subheader(f"Step {results['step']} Result")
                        if results['is_color']:
                            st.image(results['result'], width=500)
                        else:
                            st.image(results['result'], width=500)
                    
                    # Display metrics for current step
                    if 'metrics' in results and results['metrics'] is not None:
                        st.subheader("📊 Step Enhancement Metrics")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("PSNR", f"{results['metrics']['psnr']:.2f} dB")
                        with col2:
                            st.metric("Contrast", f"{results['metrics']['contrast_improvement']:.2f}x")
                        with col3:
                            st.metric("Brightness", f"{results['metrics']['brightness_change']:+.3f}")
                        with col4:
                            st.metric("MSE", f"{results['metrics']['mse']:.6f}")
        
        else:
            # Show original image only
            st.info("👆 Configure parameters in the sidebar and click the process button")
            st.image(image, caption="Original Image", width=600)
    
    else:
        st.info("👈 Please upload an image to get started")
        st.markdown("""
        ### 🎯 Features:
        - **Complete Pipeline**: Process the entire enhancement pipeline in one click
        - **Step-by-Step**: Explore each processing step individually
        - **Real-time Parameter Control**: Adjust parameters and see results instantly
        - **Multi-View Display**: View results in Before/After, All Stages, or Stage Results tabs
        - **Educational**: Perfect for understanding image enhancement algorithms
        """)

if __name__ == "__main__":
    main()

