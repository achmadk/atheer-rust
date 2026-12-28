use atheer_core::model_credential::ModelCredential;

/// FFI-local mirror of [`ModelCredential`].
///
/// The core enum lives in `atheer-core`, so exposing it directly makes
/// UniFFI treat it as an external type from the `atheer_core` crate and
/// generate imports (`uniffi.atheer_core.*`) for a bindings package that
/// is never shipped. Defining the enum here (like `AtheerGuardrailLevel`
/// and `AtheerPrivacyMode`) keeps the generated bindings self-contained.
#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum AtheerModelCredential {
    ServerDistributed {
        key_id: String,
        nonce: Vec<u8>,
        wrapped_key: Option<Vec<u8>>,
    },
    DeviceDerived {
        salt: Vec<u8>,
        nonce: Vec<u8>,
    },
    Custom {
        scheme_name: String,
        config: Vec<u8>,
    },
}

impl From<ModelCredential> for AtheerModelCredential {
    fn from(credential: ModelCredential) -> Self {
        match credential {
            ModelCredential::ServerDistributed {
                key_id,
                nonce,
                wrapped_key,
            } => AtheerModelCredential::ServerDistributed {
                key_id,
                nonce,
                wrapped_key,
            },
            ModelCredential::DeviceDerived { salt, nonce } => {
                AtheerModelCredential::DeviceDerived { salt, nonce }
            }
            ModelCredential::Custom {
                scheme_name,
                config,
            } => AtheerModelCredential::Custom {
                scheme_name,
                config,
            },
        }
    }
}

impl From<AtheerModelCredential> for ModelCredential {
    fn from(credential: AtheerModelCredential) -> Self {
        match credential {
            AtheerModelCredential::ServerDistributed {
                key_id,
                nonce,
                wrapped_key,
            } => ModelCredential::ServerDistributed {
                key_id,
                nonce,
                wrapped_key,
            },
            AtheerModelCredential::DeviceDerived { salt, nonce } => {
                ModelCredential::DeviceDerived { salt, nonce }
            }
            AtheerModelCredential::Custom {
                scheme_name,
                config,
            } => ModelCredential::Custom {
                scheme_name,
                config,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip_server_distributed() {
        let core = ModelCredential::ServerDistributed {
            key_id: "key-1".into(),
            nonce: vec![1, 2, 3],
            wrapped_key: Some(vec![4, 5]),
        };
        let ffi: AtheerModelCredential = core.clone().into();
        let back: ModelCredential = ffi.into();
        assert_eq!(back, core);
    }

    #[test]
    fn test_roundtrip_device_derived_and_custom() {
        let core = ModelCredential::DeviceDerived {
            salt: vec![9],
            nonce: vec![8],
        };
        let back: ModelCredential = AtheerModelCredential::from(core.clone()).into();
        assert_eq!(back, core);

        let core = ModelCredential::Custom {
            scheme_name: "scheme".into(),
            config: vec![7],
        };
        let back: ModelCredential = AtheerModelCredential::from(core.clone()).into();
        assert_eq!(back, core);
    }
}
