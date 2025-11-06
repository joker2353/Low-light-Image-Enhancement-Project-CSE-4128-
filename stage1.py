import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.fftpack import fft2, ifft2, fftshift


def create_gaussian_lowpass_filter(shape, sigma):
    """
    Create a Gaussian low-pass filter in frequency domain.
    
    Args:
        shape: tuple (height, width) of the filter
        sigma: standard deviation of the Gaussian
    
    Returns:
        H: Gaussian filter in frequency domain
    """
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    
    # Create meshgrid for frequency domain
    u = np.arange(rows)
    v = np.arange(cols)
    u, v = np.meshgrid(u, v, indexing='ij')
    
    # Shift coordinates to center
    u = u - crow
    v = v - ccol
    
    # Compute distance from center
    D = np.sqrt(u**2 + v**2)
    
    # Gaussian filter: H(u,v) = exp(-D²/(2σ²))
    H = np.exp(-(D**2) / (2 * sigma**2))
    
    return H


def smooth_illumination_fft(L0, sigma=20):
    """
    Smooth illumination map using FFT and Gaussian low-pass filter.
    
    Args:
        L0: Initial illumination map
        sigma: Standard deviation for Gaussian filter
    
    Returns:
        L_smooth: Smoothed illumination map
    """
    # Compute FFT of illumination map
    F = fft2(L0)
    
    # Create Gaussian low-pass filter (centered)
    H = create_gaussian_lowpass_filter(L0.shape, sigma)
    
    # Shift the filter to match FFT layout (zero-frequency at corners)
    H_shifted = fftshift(H)
    
    # Apply filter in frequency domain
    F_filtered = F * H_shifted
    
    # Inverse FFT to get smoothed illumination
    L_smooth = np.abs(ifft2(F_filtered))
    
    return L_smooth


def region_wise_adaptive_gamma(image, L_smooth, block_size=16, gamma_factor=0.6):
    """
    Apply region-wise adaptive gamma correction.
    
    Args:
        image: Input image (reflectance) of shape (H, W, C)
        L_smooth: Smoothed illumination map
        block_size: Size of blocks for region-wise processing
        gamma_factor: Aggressiveness of gamma correction (0.5-0.8)
    
    Returns:
        enhanced: Gamma-corrected image
    """
    H, W, C = image.shape
    enhanced = np.copy(image)
    
    # Get maximum illumination for normalization
    L_max = L_smooth.max()
    
    # Process image in non-overlapping blocks
    for i in range(0, H, block_size):
        for j in range(0, W, block_size):
            # Define block boundaries
            i_end = min(i + block_size, H)
            j_end = min(j + block_size, W)
            
            # Extract block from illumination map
            L_block = L_smooth[i:i_end, j:j_end]
            
            # Compute mean brightness of the block
            mu_r = np.mean(L_block)
            
            # Compute adaptive gamma with reduced aggressiveness
            # gamma = 1 + gamma_factor * (1 - μᵣ / L_max)
            # Darker regions get higher gamma (more enhancement)
            gamma = 1.0 + gamma_factor * (1.0 - mu_r / L_max)
            
            # Apply gamma correction to the block
            R_block = enhanced[i:i_end, j:j_end, :]
            enhanced[i:i_end, j:j_end, :] = R_block ** gamma
    
    return enhanced


def enhance_lowlight_image(image_path, output_path='enhanced_output.png', sigma=30, block_size=8, 
                          epsilon=0.05, gamma_factor=0.5, min_illumination=0.05):
    """
    Complete Stage 1: Illumination Estimation + FFT smoothing + Adaptive Gamma.
    
    Args:
        image_path: Path to input low-light image
        output_path: Path to save enhanced image
        sigma: Standard deviation for Gaussian filter in FFT (higher = smoother)
        block_size: Block size for region-wise gamma correction
        epsilon: Small value to avoid division by zero (0.01-0.1, higher = less aggressive)
        gamma_factor: Aggressiveness of adaptive gamma (0.4-0.7, lower = more natural)
        min_illumination: Minimum illumination threshold (0.01-0.1, higher = prevents artifacts)
    """
    # Step 1: Load Image
    print("Step 1: Loading image...")
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1]
    image = image_rgb.astype(np.float32) / 255.0
    print(f"Image shape: {image.shape}")
    
    # Step 2: Compute Initial Illumination Map (L0)
    print("\nStep 2: Computing initial illumination map...")
    L0 = np.max(image, axis=2)
    print(f"Illumination map shape: {L0.shape}")
    print(f"Illumination range: [{L0.min():.3f}, {L0.max():.3f}]")
    
    # Step 3: Smooth Illumination using FFT
    print("\nStep 3: Smoothing illumination with FFT...")
    L_smooth = smooth_illumination_fft(L0, sigma=sigma)
    
    # Clip illumination to prevent extreme division (over-enhancement)
    L_smooth = np.clip(L_smooth, min_illumination, 1.0)
    print(f"Smoothed illumination range: [{L_smooth.min():.3f}, {L_smooth.max():.3f}]")
    
    # Step 4: Reflectance Recovery (channel-wise to preserve color balance)
    print("\nStep 4: Recovering reflectance...")
    
    # Ensure proper channel-wise division
    R = np.zeros_like(image)
    for c in range(3):
        R[..., c] = image[..., c] / (L_smooth + epsilon)
    
    # Clip reflectance to reasonable range before gamma
    R = np.clip(R, 0, 1)
    print(f"Reflectance range: [{R.min():.3f}, {R.max():.3f}]")
    
    # Step 5: Region-wise Adaptive Gamma Correction
    print("\nStep 5: Applying region-wise adaptive gamma correction...")
    enhanced = region_wise_adaptive_gamma(R, L_smooth, block_size=block_size, gamma_factor=gamma_factor)
    print(f"Enhanced image range before clipping: [{enhanced.min():.3f}, {enhanced.max():.3f}]")
    
    # Step 6: Clip to valid range
    enhanced = np.clip(enhanced, 0, 1)
    print(f"Enhanced image range after clipping: [{enhanced.min():.3f}, {enhanced.max():.3f}]")
    
    # Visualization
    print("\nStep 6: Visualizing results...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(L0, cmap='gray')
    axes[0, 1].set_title('Initial Illumination Map (L0)')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(L_smooth, cmap='gray')
    axes[1, 0].set_title('Smoothed Illumination (FFT)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(enhanced)
    axes[1, 1].set_title('Enhanced Output')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('stage1_results.png', dpi=150, bbox_inches='tight')
    print("Visualization saved as 'stage1_results.png'")
    plt.show()
    
    # Step 7: Save Enhanced Image
    print("\nStep 7: Saving enhanced image...")
    enhanced_uint8 = (enhanced * 255).astype(np.uint8)
    enhanced_bgr = cv2.cvtColor(enhanced_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, enhanced_bgr)
    print(f"Enhanced image saved as '{output_path}'")
    
    return enhanced


def main():
    """
    Main function to demonstrate the enhancement pipeline.
    """
    # Example usage
    print("=" * 60)
    print("Stage 1: Low-Light Image Enhancement")
    print("FFT-based Illumination Smoothing + Adaptive Gamma Correction")
    print("=" * 60)
    
    # You need to provide your own low-light image path
    image_path = 'input_lowlight.jpg'  # Change this to your image path
    
    # Check if file exists
    import os
    if not os.path.exists(image_path):
        print(f"\n⚠️  Warning: '{image_path}' not found!")
        print("Please place a low-light image in the current directory")
        print("or modify the 'image_path' variable in the script.")
        print("\nCreating a synthetic low-light test image...")
        
        # Create a synthetic low-light image for testing
        test_img = np.random.rand(256, 256, 3) * 0.3  # Dark image
        test_img_uint8 = (test_img * 255).astype(np.uint8)
        test_img_bgr = cv2.cvtColor(test_img_uint8, cv2.COLOR_RGB2BGR)
        cv2.imwrite(image_path, test_img_bgr)
        print(f"Synthetic test image created: '{image_path}'")
    
    # Run enhancement
    try:
        enhanced = enhance_lowlight_image(
            image_path=image_path,
            output_path='enhanced_output.png',
            sigma=30,                  # FFT Gaussian filter (higher = smoother)
            block_size=8,              # Block size for adaptive gamma (smaller = less blocky)
            epsilon=0.05,              # Epsilon for division stability (higher = less aggressive)
            gamma_factor=0.5,          # Adaptive gamma aggressiveness (0.4-0.7)
            min_illumination=0.05      # Minimum illumination threshold (higher = safer)
        )
        print("\n✅ Enhancement completed successfully!")
    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()

