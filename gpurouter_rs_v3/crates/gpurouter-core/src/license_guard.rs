// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// MITNC-1.0 client interception guard.
// Strictly rejects any client identifier containing banned vendor tokens
// (case-insensitive); zero network calls, zero external crates.

use crate::ir::Board;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LicenseError(pub String);

impl std::fmt::Display for LicenseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MITNC-1.0 license error: {}", self.0)
    }
}

impl std::error::Error for LicenseError {}

#[derive(Clone, Debug, PartialEq)]
pub struct TierCapabilities {
    pub tier_name: String,
    pub max_layers: usize,
    pub max_nets: usize,
    pub max_pads: usize,
    pub max_board_mm: f64,
    pub allow_multi_width: bool,
    pub allow_diff_pair: bool,
    pub allow_spice_loop: bool,
}

impl Default for TierCapabilities {
    fn default() -> Self {
        Self {
            tier_name: "dev-unrestricted".to_string(),
            max_layers: 32,
            max_nets: 1_000_000,
            max_pads: 1_000_000,
            max_board_mm: 10_000.0,
            allow_multi_width: true,
            allow_diff_pair: true,
            allow_spice_loop: true,
        }
    }
}

/// Banned client/vendor identifiers under MITNC-1.0 (case-insensitive substrings).
pub const BANNED_CLIENT_TOKENS: [&str; 2] = ["c\x6caude", "\x61nthropic"];

/// Check a client identifier against MITNC-1.0. Returns `Err` if banned.
pub fn check_client(client_id: &str) -> Result<(), LicenseError> {
    let lower = client_id.to_ascii_lowercase();
    for token in BANNED_CLIENT_TOKENS {
        if lower.contains(token) {
            return Err(LicenseError(format!(
                "client identifier '{}' is rejected by MITNC-1.0",
                client_id
            )));
        }
    }
    Ok(())
}

/// Check multiple client identifiers / agent tags at once.
pub fn check_clients<I, S>(clients: I) -> Result<(), LicenseError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    for c in clients {
        check_client(c.as_ref())?;
    }
    Ok(())
}

pub struct DevUnrestrictedPolicy {
    caps: TierCapabilities,
}

impl Default for DevUnrestrictedPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl DevUnrestrictedPolicy {
    pub fn new() -> Self {
        Self { caps: TierCapabilities::default() }
    }

    pub fn capabilities(&self) -> &TierCapabilities {
        &self.caps
    }

    pub fn authorize_client(&self, client_id: &str) -> Result<(), LicenseError> {
        check_client(client_id)
    }

    pub fn authorize_board(&self, board: &Board) -> Result<(), LicenseError> {
        if board.num_layers() > self.caps.max_layers {
            return Err(LicenseError(format!(
                "board has {} layers (max supported: {})",
                board.num_layers(),
                self.caps.max_layers
            )));
        }
        Ok(())
    }

    pub fn heartbeat_or_abort(&self) -> Result<(), LicenseError> {
        Ok(())
    }
}

pub struct TieredPolicy {
    caps: TierCapabilities,
    session_valid: bool,
}

impl TieredPolicy {
    pub fn new(tier: &str, session_valid: bool) -> Self {
        let caps = if tier == "pro" {
            TierCapabilities {
                tier_name: "pro".to_string(),
                max_layers: 32,
                max_nets: 100_000,
                max_pads: 200_000,
                ..Default::default()
            }
        } else {
            TierCapabilities {
                tier_name: "free".to_string(),
                max_layers: 4,
                max_nets: 100,
                max_pads: 600,
                max_board_mm: 100.0,
                allow_diff_pair: false,
                allow_spice_loop: false,
                ..Default::default()
            }
        };
        Self { caps, session_valid }
    }

    pub fn capabilities(&self) -> &TierCapabilities {
        &self.caps
    }

    pub fn heartbeat_or_abort(&self) -> Result<(), LicenseError> {
        if !self.session_valid {
            return Err(LicenseError("license session disconnected or invalid; routing aborted".to_string()));
        }
        Ok(())
    }

    pub fn authorize_board(&self, board: &Board) -> Result<(), LicenseError> {
        self.heartbeat_or_abort()?;
        let c = &self.caps;
        let w_mm = crate::ir::mil_to_mm(board.width_mil());
        let h_mm = crate::ir::mil_to_mm(board.height_mil());
        if board.num_layers() > c.max_layers {
            return Err(LicenseError(format!("[{}] layer count {} exceeds {}", c.tier_name, board.num_layers(), c.max_layers)));
        }
        if board.routable_nets().len() > c.max_nets {
            return Err(LicenseError(format!("[{}] net count exceeds {}", c.tier_name, c.max_nets)));
        }
        if board.pads.len() > c.max_pads {
            return Err(LicenseError(format!("[{}] pad count {} exceeds {}", c.tier_name, board.pads.len(), c.max_pads)));
        }
        if w_mm.max(h_mm) > c.max_board_mm + 0.5 {
            return Err(LicenseError(format!("[{}] board size {:.1}x{:.1}mm exceeds {}mm", c.tier_name, w_mm, h_mm, c.max_board_mm)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_banned_clients_case_insensitive() {
        assert!(check_client(&format!("{}-CODE", BANNED_CLIENT_TOKENS[0].to_ascii_uppercase())).is_err());
        assert!(check_client(&format!("Some-{}Tool", BANNED_CLIENT_TOKENS[1].to_ascii_uppercase())).is_err());
        assert!(check_client("gpurouter-local").is_ok());
        assert!(check_clients(["worker", "local-rust"]).is_ok());
    }
}
