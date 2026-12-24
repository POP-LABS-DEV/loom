use thiserror::Error;

#[derive(Debug, Error)]
pub enum SpecError {
    #[error("{0}")]
    Message(String),
    #[error("spec worker is not loaded")]
    NotLoaded,
    #[error("invalid chat request: {0}")]
    Request(String),
}

impl SpecError {
    pub fn msg(text: impl Into<String>) -> Self {
        Self::Message(text.into())
    }
}
