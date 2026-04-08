import torch
import torch.nn.functional as F
from torchvision.transforms import GaussianBlur
from diffusers import StableDiffusionPipeline
from typing import Optional


def optimize_prompt_aware_noise(
    pipe: StableDiffusionPipeline,
    prompt: str,
    num_optim_steps: int = 10,
    early_t_range: int = 200,
    lr: float = 5e-4,
):
    """
    Optimize initial latent noise distribution (mu, sigma) via gradient descent.
    Fixes dtype mismatch: UNet loaded in fp16, but mu/sigma kept in fp32 for
    optimizer stability. All UNet inputs are cast to unet_dtype on the fly,
    and UNet outputs are cast back to fp32 for loss computation.
    """
    device = pipe.device
    # Detect the dtype the UNet was loaded with (fp16 or fp32)
    unet_dtype = next(pipe.unet.parameters()).dtype

    # 1. Encode text prompt, match unet_dtype
    text_input = pipe.tokenizer(
        prompt, padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True, return_tensors="pt"
    )
    with torch.no_grad():
        text_emb = pipe.text_encoder(
            text_input.input_ids.to(device)
        )[0].to(unet_dtype)  # cast to fp16 if needed

    # 2. mu & sigma in fp32 for gradient precision
    latent_shape = (1, 4, 64, 64)
    mu    = torch.zeros(latent_shape, device=device,
                        dtype=torch.float32, requires_grad=True)
    sigma = torch.ones( latent_shape, device=device,
                        dtype=torch.float32, requires_grad=True)

    # 3. Freeze UNet
    pipe.unet.eval()
    for p in pipe.unet.parameters():
        p.requires_grad = False

    # 4. Optimiser
    optimizer = torch.optim.AdamW([mu, sigma], lr=lr)
    gaussian_blur = GaussianBlur(kernel_size=5, sigma=1.0)

    for _ in range(num_optim_steps):
        optimizer.zero_grad()

        # Sample noise (fp32)
        epsilon_prime = mu + sigma * torch.randn_like(mu)

        # 5. Multi-step consistency loss L_cons
        loss_cons = torch.tensor(0.0, device=device)
        t = torch.randint(0, early_t_range, (1,), device=device)
        for k in [1, 2, 5]:
            x_t  = pipe.scheduler.add_noise(
                torch.zeros_like(epsilon_prime), epsilon_prime, t)
            t_k  = torch.clamp(t - k, min=0)
            x_tk = pipe.scheduler.add_noise(
                torch.zeros_like(epsilon_prime), epsilon_prime, t_k)

            # Cast inputs to unet_dtype, cast outputs back to fp32
            pred_t  = pipe.unet(
                x_t.to(unet_dtype),  t,
                encoder_hidden_states=text_emb).sample.float()
            pred_tk = pipe.unet(
                x_tk.to(unet_dtype), t_k,
                encoder_hidden_states=text_emb).sample.float()

            loss_cons = loss_cons + F.mse_loss(pred_t, pred_tk)

        # 6. Low-frequency structure loss L_LPF
        x_t = pipe.scheduler.add_noise(
            torch.zeros_like(epsilon_prime), epsilon_prime, t)
        x_t_low = gaussian_blur(x_t)
        loss_lpf = F.mse_loss(x_t_low,
                              x_t_low.detach().mean(dim=0, keepdim=True))

        total_loss = loss_cons + loss_lpf
        total_loss.backward()
        optimizer.step()

        # Clamp sigma without breaking autograd graph
        with torch.no_grad():
            sigma.data.clamp_(min=0.5, max=1.5)

    # 7. Final noise, normalised to N(0,1)
    with torch.no_grad():
        final = mu + sigma * torch.randn_like(mu)
        final = (final - final.mean()) / (final.std() + 1e-8)
    return final


if __name__ == "__main__":
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, torch_dtype=torch.float16, safety_checker=None
    ).to("cuda")

    prompt = "a blue sedan driving on the highway, sunny day, trees beside the road"
    structured_noise = optimize_prompt_aware_noise(pipe, prompt)

    # cast to fp16 before passing to pipeline
    latents = (structured_noise * pipe.scheduler.init_noise_sigma).to(torch.float16)
    image = pipe(prompt=prompt, latents=latents, num_inference_steps=50).images[0]
    image.save("./optimized_noise_generated_car.png")
    print("Done: ./optimized_noise_generated_car.png")
