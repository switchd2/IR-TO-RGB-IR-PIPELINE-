import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class VGGLoss(nn.Module):
    def __init__(self, device):
        super(VGGLoss, self).__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features.to(device).eval()
        for param in vgg.parameters():
            param.requires_grad = False
            
        # Extract features from layers 3, 8, 15, 22
        self.slice1 = nn.Sequential(*list(vgg.children())[:4]) # relu1_2
        self.slice2 = nn.Sequential(*list(vgg.children())[4:9]) # relu2_2
        self.slice3 = nn.Sequential(*list(vgg.children())[9:16]) # relu3_3
        self.slice4 = nn.Sequential(*list(vgg.children())[16:23]) # relu4_3
        
        self.criterion = nn.L1Loss()

    def forward(self, x, y):
        x_slices = []
        y_slices = []
        
        x_slice = self.slice1(x)
        y_slice = self.slice1(y)
        x_slices.append(x_slice)
        y_slices.append(y_slice)
        
        x_slice = self.slice2(x_slice)
        y_slice = self.slice2(y_slice)
        x_slices.append(x_slice)
        y_slices.append(y_slice)
        
        x_slice = self.slice3(x_slice)
        y_slice = self.slice3(y_slice)
        x_slices.append(x_slice)
        y_slices.append(y_slice)
        
        x_slice = self.slice4(x_slice)
        y_slice = self.slice4(y_slice)
        x_slices.append(x_slice)
        y_slices.append(y_slice)
        
        loss = 0.0
        for x_s, y_s in zip(x_slices, y_slices):
            loss += self.criterion(x_s, y_s)
            
        return loss

def gaussian(window_size, sigma):
    gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1*mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

import math

class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, x, y):
        # Scale from [-1, 1] to [0, 1]
        x_scaled = (x + 1.0) / 2.0
        y_scaled = (y + 1.0) / 2.0
        
        (_, channel, _, _) = x.size()
        if channel == self.channel and self.window.data.type() == x.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            if x.is_cuda:
                window = window.cuda(x.get_device())
            window = window.type_as(x)
            self.window = window
            self.channel = channel
            
        ssim_val = _ssim(x_scaled, y_scaled, window, self.window_size, channel, self.size_average)
        return 1.0 - ssim_val

def compute_gradient_penalty(discriminator, real_samples, fake_samples, device):
    """
    Computes the WGAN-GP gradient penalty for a multiscale discriminator.
    """
    batch_size = real_samples.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    alpha = alpha.expand_as(real_samples)
    
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = discriminator(interpolates)
    
    gradient_penalty = 0.0
    for d_interp in d_interpolates:
        gradients = torch.autograd.grad(
            outputs=d_interp,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interp),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty += ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
    # Average the gradient penalty over the multiple discriminators
    return gradient_penalty / len(d_interpolates)

def discriminator_wgan_loss(d_real, d_fake):
    """
    Computes WGAN loss for discriminator.
    d_real and d_fake are lists of outputs from the multiscale discriminator.
    """
    loss_real = 0.0
    loss_fake = 0.0
    
    for r, f in zip(d_real, d_fake):
        loss_real += -torch.mean(r)
        loss_fake += torch.mean(f)
        
    return loss_real + loss_fake

def generator_wgan_loss(d_fake):
    """
    Computes WGAN loss for generator.
    d_fake is a list of outputs from the multiscale discriminator.
    """
    loss = 0.0
    for f in d_fake:
        loss += -torch.mean(f)
    return loss
