import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.fftpack import fft2, ifft2, fftshift

def create_gaussian_lowpass_filter(shape, sigma):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows)
    v = np.arange(cols)
    u, v = np.meshgrid(u, v, indexing='ij')
    u = u - crow
    v = v - ccol
    D = np.sqrt(u**2 + v**2)
    H = np.exp(-(D**2) / (2 * sigma**2))
    return H


def smooth_illumination_fft(L0, sigma=20):
    F = fft2(L0)
    H = create_gaussian_lowpass_filter(L0.shape, sigma)
    H_shifted = fftshift(H)
    F_filtered = F * H_shifted
    L_smooth = np.abs(ifft2(F_filtered))
    return L_smooth


def region_wise_adaptive_gamma(image, L_smooth, block_size=16, gamma_factor=0.6):

    H, W, C = image.shape
    enhanced = np.copy(image)
    
    L_max = L_smooth.max()
    for i in range(0, H, block_size):
        for j in range(0, W, block_size):
            i_end = min(i + block_size, H)
            j_end = min(j + block_size, W)
            L_block = L_smooth[i:i_end, j:j_end]
            mu_r = np.mean(L_block)
            gamma = 1.0 + gamma_factor * (1.0 - mu_r / L_max)
            
            R_block = enhanced[i:i_end, j:j_end, :]
            enhanced[i:i_end, j:j_end, :] = R_block ** gamma
    
    return enhanced


def stage1_enhancement(image, sigma=30, block_size=8, epsilon=0.05, gamma_factor=0.5, min_illumination=0.05):
  
    L0 = np.max(image, axis=2)
    L_smooth = smooth_illumination_fft(L0, sigma=sigma)
    
    L_smooth = np.clip(L_smooth, min_illumination, 1.0)

    R = np.zeros_like(image)
    for c in range(3):
        R[..., c] = image[..., c] / (L_smooth + epsilon)
    R = np.clip(R, 0, 1)
    enhanced = region_wise_adaptive_gamma(R, L_smooth, block_size=block_size, gamma_factor=gamma_factor)

    enhanced = np.clip(enhanced, 0, 1)
    return enhanced, L0, L_smooth




def apply_gaussian_blur(image, kernel_size=5, sigma=1.0):
    if kernel_size % 2 == 0:
        kernel_size += 1
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    return blurred


# def apply_histogram_equalization(image):
   
#     image_uint8 = (image * 255).astype(np.uint8)
  
#     lab = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2LAB)
#     L, A, B = cv2.split(lab)
   
#     L_eq = cv2.equalizeHist(L)
#     lab_eq = cv2.merge([L_eq, A, B])
 
#     equalized = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
#     equalized = equalized.astype(np.float32) / 255.0
#     return equalized


def apply_clahe_lab(image, clip_limit=2.0, tile_size=8, blend=0.6):

    img_u8 = (image * 255).astype(np.uint8)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    L_clahe = clahe.apply(L)

   
    L_blend = cv2.addWeighted(L, 1.0 - blend, L_clahe, blend, 0)

    lab_out = cv2.merge([L_blend, A, B])
    rgb = cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return np.clip(rgb, 0, 1)


# def apply_edge_detection(image, threshold1=50, threshold2=150):
#     gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
#     edges = cv2.Canny(gray, threshold1, threshold2)
#     edges = edges.astype(np.float32) / 255.0
#     return edges


def apply_unsharp_masking(image, blur_kernel=5, blur_sigma=1.0, strength=1.5):
    blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), blur_sigma)
    sharpened = image + strength * (image - blurred)
    sharpened = np.clip(sharpened, 0, 1)
    return sharpened


def calculate_simple_metrics(original, enhanced):

    metrics = {}
    
    mse = np.mean((original - enhanced) ** 2)
    metrics['mse'] = mse

    if mse > 0:
        psnr = 20 * np.log10(1.0 / np.sqrt(mse))
        metrics['psnr'] = psnr
    else:
        metrics['psnr'] = float('inf')

    original_std = np.std(original)
    enhanced_std = np.std(enhanced)
    contrast_improvement = enhanced_std / (original_std + 1e-6)
    metrics['contrast_improvement'] = contrast_improvement
    
    original_mean = np.mean(original)
    enhanced_mean = np.mean(enhanced)
    brightness_change = enhanced_mean - original_mean
    metrics['brightness_change'] = brightness_change
    
    return metrics


def stage2_simple_enhancement(image, blur_kernel=5, blur_sigma=0.8, sharpen_strength=1.2,
                              clahe_clip=2.0, clahe_tile=8, clahe_blend=0.6):

    processing_steps = {}
    
    print("Step 1: CLAHE on LAB L-channel (Color-Preserving)")
    equalized = apply_clahe_lab(image, clip_limit=clahe_clip, tile_size=clahe_tile, blend=clahe_blend)
    processing_steps['equalized'] = equalized

    print("\nStep 2: Unsharp Masking (Detail Enhancement)")
    enhanced = apply_unsharp_masking(equalized, blur_kernel=blur_kernel,
                                     blur_sigma=blur_sigma, strength=sharpen_strength)
    processing_steps['enhanced'] = enhanced
    
    print("\nStep 3: Performance Metrics")
    metrics = calculate_simple_metrics(image, enhanced)
    
    return enhanced, metrics, processing_steps



def complete_enhancement_pipeline(image_path, output_path='complete_enhanced_output.png',
                                 
                                 sigma=30, block_size=8, epsilon=0.05, gamma_factor=0.5, min_illumination=0.05,
                                 
                                 blur_kernel=5, blur_sigma=1.0, sharpen_strength=1.5,
                                 save_intermediate=True, show_visualization=True):

    
    print("\nLoading and preprocessing image...")
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    

    original_image = image_rgb.astype(np.float32) / 255.0
    print(f"Image shape: {original_image.shape}")
    print(f"Image range: [{original_image.min():.3f}, {original_image.max():.3f}]")
    
    print("\n" + "=" * 80)
    print("STAGE 1: ILLUMINATION ESTIMATION + FFT SMOOTHING + ADAPTIVE GAMMA")
    print("=" * 80)
    
    stage1_enhanced, L0, L_smooth = stage1_enhancement(
        original_image,
        sigma=sigma,
        block_size=block_size,
        epsilon=epsilon,
        gamma_factor=gamma_factor,
        min_illumination=min_illumination
    )
    
    if save_intermediate:
        stage1_uint8 = (stage1_enhanced * 255).astype(np.uint8)
        stage1_bgr = cv2.cvtColor(stage1_uint8, cv2.COLOR_RGB2BGR)
        cv2.imwrite('stage1_output.png', stage1_bgr)
        print("Stage 1 output saved as 'stage1_output.png'")
    
    print("\n" + "=" * 80)
    print("STAGE 2 SIMPLE: BASIC IMAGE ENHANCEMENT")
    print("=" * 80)
    
    stage2_enhanced, metrics, processing_steps = stage2_simple_enhancement(
        stage1_enhanced,
        blur_kernel=blur_kernel,
        blur_sigma=blur_sigma,
        sharpen_strength=sharpen_strength
    )
    
    if save_intermediate:
        stage2_uint8 = (stage2_enhanced * 255).astype(np.uint8)
        stage2_bgr = cv2.cvtColor(stage2_uint8, cv2.COLOR_RGB2BGR)
        cv2.imwrite('stage2_simple_output.png', stage2_bgr)
        print("Stage 2 Simple output saved as 'stage2_simple_output.png'")
    

    print(f"\nSaving final enhanced image as '{output_path}'...")
    final_uint8 = (stage2_enhanced * 255).astype(np.uint8)
    final_bgr = cv2.cvtColor(final_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, final_bgr)
    print(f"Final enhanced image saved as '{output_path}'")

    if show_visualization:
        print("\n" + "=" * 80)
        print("COMPREHENSIVE VISUALIZATION - ALL PROCESSING STAGES")
        print("=" * 80)
        

        fig, axes = plt.subplots(4, 4, figsize=(20, 16))
        

        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('1. Original Image\n(Input)', fontsize=10, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(L0, cmap='gray')
        axes[0, 1].set_title('2. Initial Illumination Map (L0)\nMax channel values', fontsize=10, fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(L_smooth, cmap='gray')
        axes[0, 2].set_title('3. Smoothed Illumination (FFT)\nGaussian low-pass filter', fontsize=10, fontweight='bold')
        axes[0, 2].axis('off')
        

        illum_diff = np.abs(L_smooth - L0)
        axes[0, 3].imshow(illum_diff, cmap='hot')
        axes[0, 3].set_title('4. Illumination Smoothing Effect\n|L_smooth - L0|', fontsize=10, fontweight='bold')
        axes[0, 3].axis('off')
        

        R = np.zeros_like(original_image)
        for c in range(3):
            R[..., c] = original_image[..., c] / (L_smooth + 0.05)
        R = np.clip(R, 0, 1)
        
        axes[1, 0].imshow(R)
        axes[1, 0].set_title('5. Reflectance Recovery\nI / (L_smooth + ε)', fontsize=10, fontweight='bold')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(stage1_enhanced)
        axes[1, 1].set_title('6. Stage 1 Enhanced\nAdaptive Gamma Correction', fontsize=10, fontweight='bold')
        axes[1, 1].axis('off')
        
        stage1_diff = np.abs(stage1_enhanced - original_image)
        axes[1, 2].imshow(stage1_diff)
        axes[1, 2].set_title('7. Stage 1 Enhancement\n|Stage1 - Original|', fontsize=10, fontweight='bold')
        axes[1, 2].axis('off')
        
        gamma_map = np.ones_like(L_smooth)
        L_max = L_smooth.max()
        for i in range(0, L_smooth.shape[0], 8):
            for j in range(0, L_smooth.shape[1], 8):
                i_end = min(i + 8, L_smooth.shape[0])
                j_end = min(j + 8, L_smooth.shape[1])
                L_block = L_smooth[i:i_end, j:j_end]
                mu_r = np.mean(L_block)
                gamma = 1.0 + 0.5 * (1.0 - mu_r / L_max)
                gamma_map[i:i_end, j:j_end] = gamma
        
        axes[1, 3].imshow(gamma_map, cmap='viridis')
        axes[1, 3].set_title('8. Adaptive Gamma Map\nRegion-wise gamma values', fontsize=10, fontweight='bold')
        axes[1, 3].axis('off')
        

        axes[2, 0].imshow(processing_steps['equalized'])
        axes[2, 0].set_title('9. LAB L-Equalized\n(Color-Preserving Contrast)', fontsize=10, fontweight='bold')
        axes[2, 0].axis('off')
        

        unsharp_effect = processing_steps['enhanced'] - processing_steps['equalized']
        axes[2, 1].imshow(np.abs(unsharp_effect))
        axes[2, 1].set_title('10. Unsharp Masking Effect\nDetail enhancement', fontsize=10, fontweight='bold')
        axes[2, 1].axis('off')
        

        axes[2, 2].imshow(processing_steps['enhanced'])
        axes[2, 2].set_title('11. Final Enhanced Image\nComplete Pipeline Output', fontsize=10, fontweight='bold')
        axes[2, 2].axis('off')
        

        complete_diff = np.abs(processing_steps['enhanced'] - original_image)
        axes[2, 3].imshow(complete_diff)
        axes[2, 3].set_title('12. Complete Enhancement\n|Final - Original|', fontsize=10, fontweight='bold')
        axes[2, 3].axis('off')
        

        comparison = np.hstack([original_image, stage2_enhanced])
        axes[3, 0].imshow(comparison)
        axes[3, 0].set_title('13. Before/After Comparison\nOriginal | Final', fontsize=10, fontweight='bold')
        axes[3, 0].axis('off')
        

        axes[3, 3].text(0.1, 0.9, f"ENHANCEMENT METRICS", fontsize=12, fontweight='bold', transform=axes[3, 3].transAxes)
        axes[3, 3].text(0.1, 0.8, f"PSNR: {metrics['psnr']:.2f} dB", fontsize=10, transform=axes[3, 3].transAxes)
        axes[3, 3].text(0.1, 0.7, f"Contrast: {metrics['contrast_improvement']:.2f}x", fontsize=10, transform=axes[3, 3].transAxes)
        axes[3, 3].text(0.1, 0.6, f"Brightness: {metrics['brightness_change']:+.3f}", fontsize=10, transform=axes[3, 3].transAxes)
        axes[3, 3].text(0.1, 0.5, f"MSE: {metrics['mse']:.6f}", fontsize=10, transform=axes[3, 3].transAxes)
        axes[3, 3].text(0.1, 0.3, f"Original Range:\n[{original_image.min():.3f}, {original_image.max():.3f}]", 
                       fontsize=9, transform=axes[3, 3].transAxes)
        axes[3, 3].text(0.1, 0.1, f"Final Range:\n[{stage2_enhanced.min():.3f}, {stage2_enhanced.max():.3f}]", 
                       fontsize=9, transform=axes[3, 3].transAxes)
        axes[3, 3].set_xlim(0, 1)
        axes[3, 3].set_ylim(0, 1)
        axes[3, 3].axis('off')
        
        plt.tight_layout()
        plt.savefig('complete_pipeline_all_stages.png', dpi=150, bbox_inches='tight')
        print("Complete pipeline visualization with all stages saved as 'complete_pipeline_all_stages.png'")
        plt.show()
        
        print("\nCreating detailed Stage 1 visualization...")
        fig2, axes2 = plt.subplots(2, 3, figsize=(15, 10))
        
        axes2[0, 0].imshow(original_image)
        axes2[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes2[0, 0].axis('off')
        
        axes2[0, 1].imshow(L0, cmap='gray')
        axes2[0, 1].set_title('Initial Illumination Map (L0)', fontsize=12, fontweight='bold')
        axes2[0, 1].axis('off')
        
        axes2[0, 2].imshow(L_smooth, cmap='gray')
        axes2[0, 2].set_title('Smoothed Illumination (FFT)', fontsize=12, fontweight='bold')
        axes2[0, 2].axis('off')
        
        axes2[1, 0].imshow(R)
        axes2[1, 0].set_title('Recovered Reflectance', fontsize=12, fontweight='bold')
        axes2[1, 0].axis('off')
        
        axes2[1, 1].imshow(stage1_enhanced)
        axes2[1, 1].set_title('Stage 1 Enhanced Output', fontsize=12, fontweight='bold')
        axes2[1, 1].axis('off')
        
        stage1_diff = np.abs(stage1_enhanced - original_image)
        axes2[1, 2].imshow(stage1_diff)
        axes2[1, 2].set_title('Stage 1 Enhancement Effect', fontsize=12, fontweight='bold')
        axes2[1, 2].axis('off')
        
        plt.suptitle('STAGE 1: Illumination Estimation + FFT Smoothing + Adaptive Gamma', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('stage1_detailed_visualization.png', dpi=150, bbox_inches='tight')
        print("Stage 1 detailed visualization saved as 'stage1_detailed_visualization.png'")
        plt.show()
        

        print("\nCreating detailed Stage 2 visualization...")
        fig3, axes3 = plt.subplots(2, 3, figsize=(15, 10))
        
        axes3[0, 0].imshow(stage1_enhanced)
        axes3[0, 0].set_title('Stage 1 Output (Input to Stage 2)', fontsize=12, fontweight='bold')
        axes3[0, 0].axis('off')
        
        axes3[0, 1].imshow(processing_steps['equalized'])
        axes3[0, 1].set_title('After LAB L-CLAHE (blended)', fontsize=12, fontweight='bold')
        axes3[0, 1].axis('off')
        
        stage1_uint8_viz = (stage1_enhanced * 255).astype(np.uint8)
        eq_uint8_viz = (processing_steps['equalized'] * 255).astype(np.uint8)
        stage1_L = cv2.cvtColor(stage1_uint8_viz, cv2.COLOR_RGB2LAB)[:, :, 0].flatten()
        eq_L = cv2.cvtColor(eq_uint8_viz, cv2.COLOR_RGB2LAB)[:, :, 0].flatten()
        axes3[0, 2].hist(stage1_L, bins=256, range=(0, 255), color='gray', alpha=0.5, label='Before (L)')
        axes3[0, 2].hist(eq_L, bins=256, range=(0, 255), color='orange', alpha=0.5, label='After (L)')
        axes3[0, 2].set_title('L-Channel Histogram\nBefore vs After CLAHE', fontsize=12, fontweight='bold')
        axes3[0, 2].legend(fontsize=8)
        
        axes3[1, 0].imshow(processing_steps['enhanced'])
        axes3[1, 0].set_title('Final Enhanced Image', fontsize=12, fontweight='bold')
        axes3[1, 0].axis('off')
        
        axes3[1, 1].imshow(stage2_enhanced)
        axes3[1, 1].set_title('Stage 2 Final Output', fontsize=12, fontweight='bold')
        axes3[1, 1].axis('off')
        
        stage2_diff = np.abs(stage2_enhanced - stage1_enhanced)
        axes3[1, 2].imshow(stage2_diff)
        axes3[1, 2].set_title('Stage 2 Enhancement Effect', fontsize=12, fontweight='bold')
        axes3[1, 2].axis('off')
        
        plt.suptitle('STAGE 2: Basic Image Enhancement Pipeline', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('stage2_detailed_visualization.png', dpi=150, bbox_inches='tight')
        print("Stage 2 detailed visualization saved as 'stage2_detailed_visualization.png'")
        plt.show()
    


    return stage2_enhanced, stage1_enhanced, stage2_enhanced, metrics


def main():

    import os
    
    image_path = r'C:\Users\User\Downloads\abc.jpg'  
    
    if not os.path.exists(image_path):
        test_img = np.random.rand(256, 256, 3) * 0.3  
        test_img_uint8 = (test_img * 255).astype(np.uint8)
        test_img_bgr = cv2.cvtColor(test_img_uint8, cv2.COLOR_RGB2BGR)
        cv2.imwrite(image_path, test_img_bgr)
        print(f"Synthetic test image created: '{image_path}'")
    

    try:
        final_enhanced, stage1_enhanced, stage2_enhanced, metrics = complete_enhancement_pipeline(
            image_path=image_path,
            output_path='complete_enhanced_output.png',
           
            sigma=30,
            block_size=8,
            epsilon=0.05,
            gamma_factor=0.5,
            min_illumination=0.05,
            blur_kernel=5,
            blur_sigma=1.0,
            sharpen_strength=1.5,
            save_intermediate=True,
            show_visualization=True
        )
  
    except Exception as e:
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
