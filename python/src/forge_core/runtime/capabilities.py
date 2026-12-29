from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    image_transport: bool | None = None
    model_input_modalities: tuple[str, ...] | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    supports_tools: bool = True

    @property
    def accepts_images(self) -> bool:
        return self.image_transport is not False and (
            self.model_input_modalities is None or 'image' in self.model_input_modalities)
