//! What goes into the record, and what is a value of its own.

use super::super::plan::Plan;
use super::super::{Layout, Number, MAX_RECORD};
use super::{Field, Kind, SchemaError, Where, Who, WorldSchema, MAX_COMPONENTS, MAX_PLAIN};
use crate::component::type_name;
use crate::replication::{ReplicationCondition as Condition, ReplicationEncoding as Encoding, ReplicationRegistry};

/// `None`: no player is told.
fn who(condition: Condition) -> Option<Who> {
    match condition {
        Condition::Always | Condition::ServerAuthority | Condition::Multicast => Some(Who::Near),
        Condition::ClientAuthority => Some(Who::Theirs),
        Condition::SkipOwner | Condition::SimulatedOnly => Some(Who::NearButOwner),
        Condition::OwnerOnly | Condition::AutonomousOnly | Condition::ServerToClient => Some(Who::Owner),
        Condition::InitialOnly => Some(Who::Once),
        Condition::ClientToServer => None,
    }
}

/// Bytes a number has in a record.
fn width(number: &Number) -> usize {
    if number.wrap.is_some() {
        2
    } else {
        4
    }
}

fn can_be(number: &Number) -> bool {
    let positive = |v: f64| v.is_finite() && v > 0.0;
    let turn = |wrap: f64| positive(wrap) && (0.5..=65_536.5).contains(&(wrap / number.step));
    positive(number.step) && number.wrap.is_none_or(turn)
}

/// Where the position is: its kind and its field.
fn find_position(kinds: &[Kind], encodings: &[Vec<Encoding>]) -> Result<(usize, usize, f64), SchemaError> {
    let mut found: Option<(usize, usize, f64)> = None;
    for (at, (kind, encodings)) in kinds.iter().zip(encodings).enumerate() {
        for (field, encoding) in encodings.iter().enumerate() {
            let Encoding::Position { step } = *encoding else { continue };
            if kind.fields[field].ops.numbers != 3 || !can_be(&Number::steps(step)) {
                return Err(SchemaError::BadNumber(kind.name));
            }
            if let Some((other, ..)) = found {
                return Err(SchemaError::TwoPositions(kinds[other].name, kind.name));
            }
            found = Some((at, field, step));
        }
    }
    found.ok_or(SchemaError::NoPosition)
}

pub(super) fn make(registry: &ReplicationRegistry, cell_size: f64) -> Result<WorldSchema, SchemaError> {
    let mut schemas: Vec<_> = registry.schemas.values().filter(|schema| schema.row_ops.is_some()).collect();
    schemas.sort_unstable_by_key(|schema| type_name(schema.component_type));
    let (mut kinds, mut encodings) = (Vec::new(), Vec::new());
    for schema in schemas {
        let Some(row_ops) = schema.row_ops else { continue };
        let (mut fields, mut how) = (Vec::new(), Vec::new());
        for field in &schema.fields {
            let (Some(ops), Some(who)) = (&field.value, who(field.condition)) else { continue };
            // Each gets its place below.
            fields.push(Field { place: Where::Value(0), who, ops: ops.clone() });
            how.push(field.encoding.clone());
        }
        let name = type_name(schema.component_type);
        kinds.push(Kind { component: schema.component_type, name, fields, new_value: row_ops.new_value });
        encodings.push(how);
    }
    let (position, field, step) = find_position(&kinds, &encodings)?;
    if kinds.len() > MAX_COMPONENTS {
        return Err(SchemaError::TooMany);
    }

    let mut numbers = vec![Number::steps(step); 3];
    let mut rest = vec![0.0; 3];
    let (mut size, mut plain) = (12, 0);
    kinds[position].fields[field].place = Where::Numbers(0);
    let mut values = Vec::new();
    for (at, (kind, encodings)) in kinds.iter_mut().zip(&encodings).enumerate() {
        let usual = (kind.new_value)();
        for (index, (field, encoding)) in kind.fields.iter_mut().zip(encodings).enumerate() {
            // Those near all get the same bytes. A client leaves out what is not for it, or is its own.
            let near = !matches!(field.who, Who::Owner | Who::Once);
            match encoding {
                Encoding::Position { .. } => continue,
                Encoding::Quantized(number) => {
                    let count = field.ops.numbers;
                    if count == 0 || !can_be(number) {
                        return Err(SchemaError::BadNumber(kind.name));
                    }
                    if near && size + count * width(number) <= MAX_RECORD {
                        size += count * width(number);
                        field.place = Where::Numbers(numbers.len());
                        numbers.resize(numbers.len() + count, *number);
                        rest.resize(rest.len() + count, 0.0);
                        let from = rest.len() - count;
                        (field.ops.put)(&*usual, &mut rest[from..]);
                        continue;
                    }
                }
                _ => {
                    let bytes = field.ops.size.filter(|bytes| near && *bytes <= MAX_PLAIN && size + bytes <= MAX_RECORD);
                    if let Some(bytes) = bytes {
                        size += bytes;
                        field.place = Where::Plain(plain, bytes);
                        plain += bytes;
                        continue;
                    }
                }
            }
            let number = u16::try_from(values.len() + 1).map_err(|_| SchemaError::TooMany)?;
            field.place = Where::Value(number);
            values.push((at as u16, index as u16));
        }
    }
    let layout = Layout { numbers, bytes: plain, cell_size, rest };
    // Refuses a cell size that cannot be.
    Plan::new(&layout);
    Ok(WorldSchema { kinds, position, values, layout })
}

pub(super) fn fingerprint(schema: &WorldSchema) -> u64 {
    let mut said = format!("{:x} {}", Plan::new(&schema.layout).fingerprint(&schema.layout), schema.position);
    for kind in &schema.kinds {
        said += &format!("\n{}", kind.name);
        for field in &kind.fields {
            said += &format!(" {:?} {:?} {:?} {}", field.place, field.who, field.ops.size, field.ops.numbers);
        }
    }
    said.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3))
}
