import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None].float() * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class Block(nn.Module):
    def __init__(self, in_c, out_c, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_c)
        if up:
            self.conv1 = nn.Conv2d(2 * in_c, out_c, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_c, out_c, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
            self.transform = nn.Conv2d(out_c, out_c, 4, 2, 1)
            
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, t):
        h = self.bn1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(...,) + (None,) * 2]
        h = h + time_emb
        h = self.bn2(self.relu(self.conv2(h)))
        return self.transform(h)

class DiffusionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=2, time_emb_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )

        self.down1 = Block(in_channels, 64, time_emb_dim) # 128
        self.down2 = Block(64, 128, time_emb_dim) # 64
        self.down3 = Block(128, 256, time_emb_dim) # 32
        
        self.bot1 = nn.Conv2d(256, 512, 3, padding=1)
        self.bot2 = nn.Conv2d(512, 512, 3, padding=1)
        self.bot3 = nn.Conv2d(512, 256, 3, padding=1)
        
        self.up1 = Block(256, 128, time_emb_dim, up=True) # 64
        self.up2 = Block(128, 64, time_emb_dim, up=True) # 128
        self.up3 = Block(64, 32, time_emb_dim, up=True) # 256
        
        self.out = nn.Conv2d(32, out_channels, 3, padding=1)

    def forward(self, x, t, cond):
        t_emb = self.time_mlp(t)
        
        x_cond = torch.cat([x, cond], dim=1)
        
        x1 = self.down1(x_cond, t_emb)
        x2 = self.down2(x1, t_emb)
        x3 = self.down3(x2, t_emb)
        
        b = self.bot1(x3)
        b = nn.ReLU()(b)
        b = self.bot2(b)
        b = nn.ReLU()(b)
        b = self.bot3(b)
        b = nn.ReLU()(b)
        
        u1 = self.up1(torch.cat([b, x3], dim=1), t_emb)
        u2 = self.up2(torch.cat([u1, x2], dim=1), t_emb)
        u3 = self.up3(torch.cat([u2, x1], dim=1), t_emb)
        
        return self.out(u3)

class ColorizationDiffusion(nn.Module):
    def __init__(self, timesteps=1000):
        super().__init__()
        self.model = DiffusionUNet()
        self.timesteps = timesteps
        
        beta_start = 0.0001
        beta_end = 0.02
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        
    def forward(self, ab, L):
        B = ab.shape[0]
        device = ab.device
        
        t = torch.randint(0, self.timesteps, (B,), device=device).long()
        noise = torch.randn_like(ab)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        x_noisy = sqrt_alphas_cumprod_t * ab + sqrt_one_minus_alphas_cumprod_t * noise
        
        noise_pred = self.model(x_noisy, t, L)
        return noise_pred, noise

    @torch.no_grad()
    def sample(self, L, inference_steps=15):
        B, _, H, W = L.shape
        device = L.device
        
        x = torch.randn((B, 2, H, W), device=device)
        
        times = torch.linspace(-1, self.timesteps - 1, steps=inference_steps + 1).long().to(device)
        
        for i in reversed(range(1, inference_steps + 1)):
            time = times[i]
            time_next = times[i - 1]
            
            t = torch.full((B,), time, device=device, dtype=torch.long)
            noise_pred = self.model(x, t, L)
            
            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next] if time_next >= 0 else torch.tensor(1.0, device=device)
            
            # Predict x0
            x0_pred = (x - torch.sqrt(1 - alpha) * noise_pred) / torch.sqrt(alpha)
            
            # Get direction to x_t
            dir_xt = torch.sqrt(1 - alpha_next) * noise_pred
            
            x = torch.sqrt(alpha_next) * x0_pred + dir_xt
            
        return x

def weights_init_normal(m):
    pass
