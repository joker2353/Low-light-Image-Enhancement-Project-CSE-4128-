import numpy as np
import cv2
import matplotlib.pyplot as plt


def apply_gaussian_blur(image, kernel_size=5, sigma=1.0):

    if kernel_size % 2 == 0:
        kernel_size += 1

    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    return blurred


def apply_histogram_equalization(image):
    image_uint8 = (image * 255).astype(np.uint8)
    
 
    hsv = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2HSV)
    H, S, V = cv2.split(hsv)
    V_equalized = cv2.equalizeHist(V)
    hsv_equalized = cv2.merge([H, S, V_equalized])
    equalized = cv2.cvtColor(hsv_equalized, cv2.COLOR_HSV2RGB)
    
    equalized = equalized.astype(np.float32) / 255.0
    
    return equalized


def apply_edge_detection(image, threshold1=50, threshold2=150):

    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, threshold1, threshold2)
    edges = edges.astype(np.float32) / 255.0
    
    return edges


def apply_unsharp_masking(image, blur_kernel=5, blur_sigma=1.0, strength=1.5):
    
    blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), blur_sigma)
    sharpened = image + strength * (image - blurred)
    sharpened = np.clip(sharpened, 0, 1)
    return sharpened


def calculate_simple_metrics(original, enhanced):
    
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


def simple_stage2_enhancement(image_path, output_path='stage2_simple_output.png',
                            blur_kernel=5, blur_sigma=1.0,
                            equalize_hist=True,
                            edge_threshold1=50, edge_threshold2=150,
                            sharpen_strength=1.5):
    print("=" * 60)
    print("Simplified Stage 2: Basic Image Enhancement")
    print("=" * 60)
    
    # Step 1: Load Image
    print("\nStep 1: Loading image...")
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Convert to RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1]
    image = image_rgb.astype(np.float32) / 255.0
    print(f"Image shape: {image.shape}")
    print(f"Image range: [{image.min():.3f}, {image.max():.3f}]")
    
    # Step 2: Gaussian Blur (Noise Reduction)
    print("\n" + "=" * 60)
    print("Step 2: Gaussian Blur (Noise Reduction)")
    print("=" * 60)
    blurred = apply_gaussian_blur(image, kernel_size=blur_kernel, sigma=blur_sigma)
    
    # Step 3: Histogram Equalization (Contrast Enhancement)
    if equalize_hist:
        print("\n" + "=" * 60)
        print("Step 3: Histogram Equalization (Contrast Enhancement)")
        print("=" * 60)
        equalized = apply_histogram_equalization(blurred)
    else:
        equalized = blurred
    
    # Step 4: Edge Detection (Detail Analysis)
    print("\n" + "=" * 60)
    print("Step 4: Edge Detection (Detail Analysis)")
    print("=" * 60)
    edges = apply_edge_detection(equalized, threshold1=edge_threshold1, threshold2=edge_threshold2)
    
    # Step 5: Unsharp Masking (Detail Enhancement)
    print("\n" + "=" * 60)
    print("Step 5: Unsharp Masking (Detail Enhancement)")
    print("=" * 60)
    enhanced = apply_unsharp_masking(equalized, blur_kernel=blur_kernel, 
                                   blur_sigma=blur_sigma, strength=sharpen_strength)
    
    # Step 6: Calculate Metrics
    print("\n" + "=" * 60)
    print("Step 6: Performance Metrics")
    print("=" * 60)
    metrics = calculate_simple_metrics(image, enhanced)
    
    # Step 7: Visualization
    print("\n" + "=" * 60)
    print("Step 7: Visualization")
    print("=" * 60)
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Row 1: Main processing steps
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(blurred)
    axes[0, 1].set_title('After Gaussian Blur\n(Noise Reduction)')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(equalized)
    axes[0, 2].set_title('After Histogram Equalization\n(Contrast Enhancement)')
    axes[0, 2].axis('off')
    
    # Row 2: Detail analysis and final result
    axes[1, 0].imshow(edges, cmap='gray')
    axes[1, 0].set_title('Edge Detection\n(Detail Analysis)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(enhanced)
    axes[1, 1].set_title('Final Enhanced Image\n(Unsharp Masking)')
    axes[1, 1].axis('off')
    
    # Difference map
    diff = np.abs(enhanced - image)
    axes[1, 2].imshow(diff)
    axes[1, 2].set_title('Enhancement Difference Map\n(What Changed)')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('stage2_simple_results.png', dpi=150, bbox_inches='tight')
    print("Visualization saved as 'stage2_simple_results.png'")
    plt.show()
    
    # Step 8: Save Enhanced Image
    print("\nStep 8: Saving enhanced image...")
    enhanced_uint8 = (enhanced * 255).astype(np.uint8)
    enhanced_bgr = cv2.cvtColor(enhanced_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, enhanced_bgr)
    print(f"Enhanced image saved as '{output_path}'")
    
    return enhanced, metrics


def main():
    """
    Main function to demonstrate simplified Stage 2.
    """
    import os
    
    # Check if Stage 1 output exists
    image_path = 'enhanced_output.png'
    
    if not os.path.exists(image_path):
        print(f"⚠️  Stage 1 output '{image_path}' not found!")
        print("Using alternative input...")
        
        # Try other common names
        alternatives = ['input_lowlight.jpg', 'test.jpg', 'test.png']
        found = False
        
        for alt in alternatives:
            if os.path.exists(alt):
                image_path = alt
                found = True
                print(f"Using '{image_path}'")
                break
        
        if not found:
            print("Creating a test image...")
            # Create a test image
            test_img = np.random.rand(256, 256, 3) * 0.5 + 0.3
            test_img_uint8 = (test_img * 255).astype(np.uint8)
            test_img_bgr = cv2.cvtColor(test_img_uint8, cv2.COLOR_RGB2BGR)
            cv2.imwrite(image_path, test_img_bgr)
            print(f"Test image created: '{image_path}'")
    
    # Run simplified Stage 2 enhancement
    try:
        enhanced, metrics = simple_stage2_enhancement(
            image_path=image_path,
            output_path='stage2_simple_output.png',
            blur_kernel=5,              # Gaussian blur kernel size
            blur_sigma=1.0,             # Gaussian blur sigma
            equalize_hist=True,         # Apply histogram equalization
            edge_threshold1=50,         # Lower edge detection threshold
            edge_threshold2=150,        # Upper edge detection threshold
            sharpen_strength=1.5        # Unsharp masking strength
        )
        print("\n✅ Simplified Stage 2 enhancement completed successfully!")
        
        # Print summary
        print("\n" + "=" * 60)
        print("ENHANCEMENT SUMMARY")
        print("=" * 60)
        print(f"PSNR: {metrics['psnr']:.2f} dB")
        print(f"Contrast improvement: {metrics['contrast_improvement']:.2f}x")
        print(f"Brightness change: {metrics['brightness_change']:.3f}")
        print(f"Dynamic range: {metrics['dynamic_range_improvement']:.2f}x")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
