// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::datatypes::DataType::Timestamp;
use arrow::datatypes::{DataType, Field, FieldRef, TimeUnit};
use std::sync::Arc;

use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;

#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = r#"
Returns the current timestamp in the system configured timezone (None by default).

The `now()` return value is determined at query time and will return the same timestamp, no matter when in the query plan the function executes.

The unit of the result is set by `datafusion.execution.default_timestamp_unit` (nanoseconds by default); the query start time is truncated to that unit.
"#,
    syntax_example = "now()",
    sql_example = r#"```sql
> SELECT now();
+----------------------------------+
| now()                            |
+----------------------------------+
| 2024-12-23T06:30:00.123456789    |
+----------------------------------+

-- The timezone of the returned timestamp depends on the session time zone
> SET datafusion.execution.time_zone = 'America/New_York';
> SELECT now();
+--------------------------------------+
| now()                                |
+--------------------------------------+
| 2024-12-23T01:30:00.123456789-05:00  |
+--------------------------------------+
```"#
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct NowFunc {
    signature: Signature,
    aliases: Vec<String>,
    timezone: Option<Arc<str>>,
    unit: TimeUnit,
}

impl Default for NowFunc {
    fn default() -> Self {
        Self::new_with_config(&ConfigOptions::default())
    }
}

impl NowFunc {
    pub fn new_with_config(config: &ConfigOptions) -> Self {
        Self {
            signature: Signature::nullary(Volatility::Stable),
            aliases: vec!["current_timestamp".to_string()],
            timezone: config
                .execution
                .time_zone
                .as_ref()
                .map(|tz| Arc::from(tz.as_str())),
            unit: config.execution.default_timestamp_unit.into(),
        }
    }
}

/// Create an implementation of `now()` that always returns the
/// specified timestamp.
///
/// The semantics of `now()` require it to return the same value
/// wherever it appears within a single statement. This value is
/// chosen during planning time.
impl ScalarUDFImpl for NowFunc {
    fn name(&self) -> &str {
        "now"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        Some(Self::new_with_config(config).into())
    }

    fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Field::new(
            self.name(),
            Timestamp(self.unit, self.timezone.clone()),
            false,
        )
        .into())
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be called instead")
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        internal_err!("invoke should not be called on a simplified now() function")
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        let Some(now_ts) = info.query_execution_start_time() else {
            return Ok(ExprSimplifyResult::Original(args));
        };

        // Truncate to the unit; `timestamp_subsec_*` is never negative, so this
        // floors, as a cast to the unit does.
        let tz = self.timezone.clone();
        let value = match self.unit {
            TimeUnit::Second => {
                ScalarValue::TimestampSecond(Some(now_ts.timestamp()), tz)
            }
            TimeUnit::Millisecond => {
                ScalarValue::TimestampMillisecond(Some(now_ts.timestamp_millis()), tz)
            }
            TimeUnit::Microsecond => {
                ScalarValue::TimestampMicrosecond(Some(now_ts.timestamp_micros()), tz)
            }
            TimeUnit::Nanosecond => {
                ScalarValue::TimestampNanosecond(now_ts.timestamp_nanos_opt(), tz)
            }
        };
        Ok(ExprSimplifyResult::Simplified(Expr::Literal(value, None)))
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datetime::common::config_with_unit;
    use chrono::{TimeZone, Utc};

    fn simplified(func: &NowFunc, info: &SimplifyContext) -> ScalarValue {
        match func.simplify(vec![], info).unwrap() {
            ExprSimplifyResult::Simplified(Expr::Literal(value, _)) => value,
            _ => panic!("now() should simplify to a literal"),
        }
    }

    #[test]
    fn now_is_in_the_default_timestamp_unit() {
        // 2023-11-14T22:13:20.987654321Z
        let start = Utc.timestamp_opt(1_700_000_000, 987_654_321).unwrap();
        let info = SimplifyContext::builder()
            .with_query_execution_start_time(Some(start))
            .build();
        let tz: Option<Arc<str>> = None;

        for (setting, data_type, value) in [
            (
                "ns",
                Timestamp(TimeUnit::Nanosecond, None),
                ScalarValue::TimestampNanosecond(Some(1_700_000_000_987_654_321), None),
            ),
            (
                "us",
                Timestamp(TimeUnit::Microsecond, None),
                ScalarValue::TimestampMicrosecond(Some(1_700_000_000_987_654), None),
            ),
            (
                "ms",
                Timestamp(TimeUnit::Millisecond, None),
                ScalarValue::TimestampMillisecond(Some(1_700_000_000_987), None),
            ),
            (
                "s",
                Timestamp(TimeUnit::Second, None),
                ScalarValue::TimestampSecond(Some(1_700_000_000), tz),
            ),
        ] {
            let func = NowFunc::new_with_config(&config_with_unit(setting));
            let field = func
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &[],
                    scalar_arguments: &[],
                })
                .unwrap();
            assert_eq!(field.data_type(), &data_type, "{setting}");
            // The value has the type of the field, and the start time is truncated
            assert_eq!(simplified(&func, &info), value, "{setting}");
        }
    }

    #[test]
    fn now_follows_the_unit_and_time_zone_of_updated_config() {
        let start = Utc.timestamp_opt(1_700_000_000, 987_654_321).unwrap();
        let info = SimplifyContext::builder()
            .with_query_execution_start_time(Some(start))
            .build();

        let mut config = config_with_unit("us");
        config.execution.time_zone = Some("+05:30".parse().unwrap());
        let updated = NowFunc::default().with_updated_config(&config).unwrap();
        let field = updated
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[],
                scalar_arguments: &[],
            })
            .unwrap();
        assert_eq!(
            field.data_type(),
            &Timestamp(TimeUnit::Microsecond, Some("+05:30".into()))
        );
        let ExprSimplifyResult::Simplified(Expr::Literal(value, _)) =
            updated.simplify(vec![], &info).unwrap()
        else {
            panic!("now() should simplify to a literal");
        };
        assert_eq!(
            value,
            ScalarValue::TimestampMicrosecond(
                Some(1_700_000_000_987_654),
                Some("+05:30".into())
            )
        );
    }
}
