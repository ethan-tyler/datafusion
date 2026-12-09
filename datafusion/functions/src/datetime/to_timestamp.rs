// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use crate::datetime::common::*;
use arrow::array::timezone::Tz;
use arrow::array::{
    Array, ArrayRef, Decimal128Array, Float16Array, Float32Array, Float64Array,
    Int64Array,
};
use arrow::datatypes::DataType::*;
use arrow::datatypes::TimeUnit::{Microsecond, Millisecond, Nanosecond, Second};
use arrow::datatypes::{
    ArrowTimestampType, DECIMAL128_MAX_PRECISION, DataType, Int64Type, TimeUnit,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType,
};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, ScalarType, ScalarValue, exec_datafusion_err, exec_err};
use datafusion_expr::sort_properties::{ExprProperties, SortProperties};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_macros::user_doc;

#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = r#"
Converts a value to a timestamp (`YYYY-MM-DDT00:00:00.000000<TZ>`) in the session time zone. Supports strings,
integer, unsigned integer, and double types as input. Strings are parsed as RFC3339 (e.g. '2023-07-20T05:44:00')
if no [Chrono formats](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) are provided. 
Strings that parse without a time zone are treated as if they are in the
session time zone, or UTC if no session time zone is set.
Integers, unsigned integers, and doubles are interpreted as seconds since the unix epoch (`1970-01-01T00:00:00Z`).

Note: `to_timestamp` returns `Timestamp(ns, TimeZone)` where the time zone is the session time zone, and the unit
is nanoseconds unless `datafusion.execution.default_timestamp_unit` sets another one (`s`, `ms` or `us`), in which
case the result is in that unit and digits finer than it are truncated. With nanoseconds, the supported range
for integer input is between`-9223372037` and `9223372036`. Supported range for string input is between
`1677-09-21T00:12:44.0` and `2262-04-11T23:47:16.0`. Please use `to_timestamp_seconds`
for the input outside of supported bounds.

The session time zone can be set using the statement `SET TIMEZONE = 'desired time zone'`.
The time zone can be a value like +00:00, 'Europe/London' etc.
"#,
    syntax_example = "to_timestamp(expression[, ..., format_n])",
    sql_example = r#"```sql
> select to_timestamp('2023-01-31T09:26:56.123456789-05:00');
+-----------------------------------------------------------+
| to_timestamp(Utf8("2023-01-31T09:26:56.123456789-05:00")) |
+-----------------------------------------------------------+
| 2023-01-31T14:26:56.123456789                             |
+-----------------------------------------------------------+
> select to_timestamp('03:59:00.123456789 05-17-2023', '%c', '%+', '%H:%M:%S%.f %m-%d-%Y');
+--------------------------------------------------------------------------------------------------------+
| to_timestamp(Utf8("03:59:00.123456789 05-17-2023"),Utf8("%c"),Utf8("%+"),Utf8("%H:%M:%S%.f %m-%d-%Y")) |
+--------------------------------------------------------------------------------------------------------+
| 2023-05-17T03:59:00.123456789                                                                          |
+--------------------------------------------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/date_time.rs)
"#,
    argument(
        name = "expression",
        description = "Expression to operate on. Can be a constant, column, or function, and any combination of arithmetic operators."
    ),
    argument(
        name = "format_n",
        description = r#"
Optional [Chrono format](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) strings to use to parse the expression.
Formats will be tried in the order they appear with the first successful one being returned. If none of the formats successfully
parse the expression an error will be returned. NULL formats are skipped. If every format is NULL the result is NULL.
Note: parsing of named timezones (e.g. 'America/New_York') using %Z is
only supported at the end of the string preceded by a space.
"#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ToTimestampFunc {
    signature: Signature,
    timezone: Option<Arc<str>>,
    /// `datafusion.execution.default_timestamp_unit`
    unit: TimeUnit,
}

#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = r#"
Converts a value to a timestamp (`YYYY-MM-DDT00:00:00<TZ>`) in the session time zone. Supports strings,
integer, unsigned integer, and double types as input. Strings are parsed as RFC3339 (e.g. '2023-07-20T05:44:00')
if no [Chrono formats](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) are provided. 
Strings that parse without a time zone are treated as if they are in the
session time zone, or UTC if no session time zone is set.
Integers, unsigned integers, and doubles are interpreted as seconds since the unix epoch (`1970-01-01T00:00:00Z`).

The session time zone can be set using the statement `SET TIMEZONE = 'desired time zone'`.
The time zone can be a value like +00:00, 'Europe/London' etc.
"#,
    syntax_example = "to_timestamp_seconds(expression[, ..., format_n])",
    sql_example = r#"```sql
> select to_timestamp_seconds('2023-01-31T09:26:56.123456789-05:00');
+-------------------------------------------------------------------+
| to_timestamp_seconds(Utf8("2023-01-31T09:26:56.123456789-05:00")) |
+-------------------------------------------------------------------+
| 2023-01-31T14:26:56                                               |
+-------------------------------------------------------------------+
> select to_timestamp_seconds('03:59:00.123456789 05-17-2023', '%c', '%+', '%H:%M:%S%.f %m-%d-%Y');
+----------------------------------------------------------------------------------------------------------------+
| to_timestamp_seconds(Utf8("03:59:00.123456789 05-17-2023"),Utf8("%c"),Utf8("%+"),Utf8("%H:%M:%S%.f %m-%d-%Y")) |
+----------------------------------------------------------------------------------------------------------------+
| 2023-05-17T03:59:00                                                                                            |
+----------------------------------------------------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/date_time.rs)
"#,
    argument(
        name = "expression",
        description = "Expression to operate on. Can be a constant, column, or function, and any combination of arithmetic operators."
    ),
    argument(
        name = "format_n",
        description = r#"
Optional [Chrono format](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) strings to use to parse the expression.
Formats will be tried in the order they appear with the first successful one being returned. If none of the formats successfully
parse the expression an error will be returned. NULL formats are skipped. If every format is NULL the result is NULL.
Note: parsing of named timezones (e.g. 'America/New_York') using %Z is
only supported at the end of the string preceded by a space.
"#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ToTimestampSecondsFunc {
    signature: Signature,
    timezone: Option<Arc<str>>,
}

#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = r#"
Converts a value to a timestamp (`YYYY-MM-DDT00:00:00.000<TZ>`) in the session time zone. Supports strings,
integer, unsigned integer, and double types as input. Strings are parsed as RFC3339 (e.g. '2023-07-20T05:44:00')
if no [Chrono formats](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) are provided. 
Strings that parse without a time zone are treated as if they are in the
session time zone, or UTC if no session time zone is set.
Integers, unsigned integers, and doubles are interpreted as milliseconds since the unix epoch (`1970-01-01T00:00:00Z`).

The session time zone can be set using the statement `SET TIMEZONE = 'desired time zone'`.
The time zone can be a value like +00:00, 'Europe/London' etc.
"#,
    syntax_example = "to_timestamp_millis(expression[, ..., format_n])",
    sql_example = r#"```sql
> select to_timestamp_millis('2023-01-31T09:26:56.123456789-05:00');
+------------------------------------------------------------------+
| to_timestamp_millis(Utf8("2023-01-31T09:26:56.123456789-05:00")) |
+------------------------------------------------------------------+
| 2023-01-31T14:26:56.123                                          |
+------------------------------------------------------------------+
> select to_timestamp_millis('03:59:00.123456789 05-17-2023', '%c', '%+', '%H:%M:%S%.f %m-%d-%Y');
+---------------------------------------------------------------------------------------------------------------+
| to_timestamp_millis(Utf8("03:59:00.123456789 05-17-2023"),Utf8("%c"),Utf8("%+"),Utf8("%H:%M:%S%.f %m-%d-%Y")) |
+---------------------------------------------------------------------------------------------------------------+
| 2023-05-17T03:59:00.123                                                                                       |
+---------------------------------------------------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/date_time.rs)
"#,
    argument(
        name = "expression",
        description = "Expression to operate on. Can be a constant, column, or function, and any combination of arithmetic operators."
    ),
    argument(
        name = "format_n",
        description = r#"
Optional [Chrono format](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) strings to use to parse the expression.
Formats will be tried in the order they appear with the first successful one being returned. If none of the formats successfully
parse the expression an error will be returned. NULL formats are skipped. If every format is NULL the result is NULL.
Note: parsing of named timezones (e.g. 'America/New_York') using %Z is
only supported at the end of the string preceded by a space.
"#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ToTimestampMillisFunc {
    signature: Signature,
    timezone: Option<Arc<str>>,
}

#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = r#"
Converts a value to a timestamp (`YYYY-MM-DDT00:00:00.000000<TZ>`) in the session time zone. Supports strings,
integer, unsigned integer, and double types as input. Strings are parsed as RFC3339 (e.g. '2023-07-20T05:44:00')
if no [Chrono formats](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) are provided. 
Strings that parse without a time zone are treated as if they are in the
session time zone, or UTC if no session time zone is set.
Integers, unsigned integers, and doubles are interpreted as microseconds since the unix epoch (`1970-01-01T00:00:00Z`).

The session time zone can be set using the statement `SET TIMEZONE = 'desired time zone'`.
The time zone can be a value like +00:00, 'Europe/London' etc.
"#,
    syntax_example = "to_timestamp_micros(expression[, ..., format_n])",
    sql_example = r#"```sql
> select to_timestamp_micros('2023-01-31T09:26:56.123456789-05:00');
+------------------------------------------------------------------+
| to_timestamp_micros(Utf8("2023-01-31T09:26:56.123456789-05:00")) |
+------------------------------------------------------------------+
| 2023-01-31T14:26:56.123456                                       |
+------------------------------------------------------------------+
> select to_timestamp_micros('03:59:00.123456789 05-17-2023', '%c', '%+', '%H:%M:%S%.f %m-%d-%Y');
+---------------------------------------------------------------------------------------------------------------+
| to_timestamp_micros(Utf8("03:59:00.123456789 05-17-2023"),Utf8("%c"),Utf8("%+"),Utf8("%H:%M:%S%.f %m-%d-%Y")) |
+---------------------------------------------------------------------------------------------------------------+
| 2023-05-17T03:59:00.123456                                                                                    |
+---------------------------------------------------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/date_time.rs)
"#,
    argument(
        name = "expression",
        description = "Expression to operate on. Can be a constant, column, or function, and any combination of arithmetic operators."
    ),
    argument(
        name = "format_n",
        description = r#"
Optional [Chrono format](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) strings to use to parse the expression.
Formats will be tried in the order they appear with the first successful one being returned. If none of the formats successfully
parse the expression an error will be returned. NULL formats are skipped. If every format is NULL the result is NULL.
Note: parsing of named timezones (e.g. 'America/New_York') using %Z is
only supported at the end of the string preceded by a space.
"#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ToTimestampMicrosFunc {
    signature: Signature,
    timezone: Option<Arc<str>>,
}

#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = r#"
Converts a value to a timestamp (`YYYY-MM-DDT00:00:00.000000000<TZ>`) in the session time zone. Supports strings,
integer, unsigned integer, and double types as input. Strings are parsed as RFC3339 (e.g. '2023-07-20T05:44:00')
if no [Chrono formats](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) are provided. 
Strings that parse without a time zone are treated as if they are in the
session time zone. Integers, unsigned integers, and doubles are interpreted as nanoseconds since the unix epoch (`1970-01-01T00:00:00Z`).

The session time zone can be set using the statement `SET TIMEZONE = 'desired time zone'`.
The time zone can be a value like +00:00, 'Europe/London' etc.
"#,
    syntax_example = "to_timestamp_nanos(expression[, ..., format_n])",
    sql_example = r#"```sql
> select to_timestamp_nanos('2023-01-31T09:26:56.123456789-05:00');
+-----------------------------------------------------------------+
| to_timestamp_nanos(Utf8("2023-01-31T09:26:56.123456789-05:00")) |
+-----------------------------------------------------------------+
| 2023-01-31T14:26:56.123456789                                   |
+-----------------------------------------------------------------+
> select to_timestamp_nanos('03:59:00.123456789 05-17-2023', '%c', '%+', '%H:%M:%S%.f %m-%d-%Y');
+--------------------------------------------------------------------------------------------------------------+
| to_timestamp_nanos(Utf8("03:59:00.123456789 05-17-2023"),Utf8("%c"),Utf8("%+"),Utf8("%H:%M:%S%.f %m-%d-%Y")) |
+--------------------------------------------------------------------------------------------------------------+
| 2023-05-17T03:59:00.123456789                                                                                |
+--------------------------------------------------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/date_time.rs)
"#,
    argument(
        name = "expression",
        description = "Expression to operate on. Can be a constant, column, or function, and any combination of arithmetic operators."
    ),
    argument(
        name = "format_n",
        description = r#"
Optional [Chrono format](https://docs.rs/chrono/latest/chrono/format/strftime/index.html) strings to use to parse the expression.
Formats will be tried in the order they appear with the first successful one being returned. If none of the formats successfully
parse the expression an error will be returned. NULL formats are skipped. If every format is NULL the result is NULL.
Note: parsing of named timezones (e.g. 'America/New_York') using %Z is
only supported at the end of the string preceded by a space.
"#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ToTimestampNanosFunc {
    signature: Signature,
    timezone: Option<Arc<str>>,
}

/// Macro to generate boilerplate constructors and config methods for ToTimestamp* functions.
/// Generates: Default impl, deprecated new(), new_with_config(), and extracts timezone from ConfigOptions.
macro_rules! impl_to_timestamp_constructors {
    ($func:ty) => {
        impl Default for $func {
            fn default() -> Self {
                Self::new_with_config(&ConfigOptions::default())
            }
        }

        impl $func {
            #[deprecated(since = "52.0.0", note = "use `new_with_config` instead")]
            /// Deprecated constructor retained for backwards compatibility.
            ///
            /// Prefer `new_with_config` which allows specifying the
            /// timezone via [`ConfigOptions`]. This helper now mirrors the
            /// canonical default offset (None) provided by `ConfigOptions::default()`.
            pub fn new() -> Self {
                Self::new_with_config(&ConfigOptions::default())
            }

            pub fn new_with_config(config: &ConfigOptions) -> Self {
                Self {
                    signature: Signature::variadic_any(Volatility::Immutable),
                    timezone: config
                        .execution
                        .time_zone
                        .as_ref()
                        .map(|tz| Arc::from(tz.as_str())),
                }
            }
        }
    };
}

impl_to_timestamp_constructors!(ToTimestampSecondsFunc);
impl_to_timestamp_constructors!(ToTimestampMillisFunc);
impl_to_timestamp_constructors!(ToTimestampMicrosFunc);
impl_to_timestamp_constructors!(ToTimestampNanosFunc);

impl Default for ToTimestampFunc {
    fn default() -> Self {
        Self::new_with_config(&ConfigOptions::default())
    }
}

impl ToTimestampFunc {
    #[deprecated(since = "52.0.0", note = "use `new_with_config` instead")]
    /// Deprecated constructor retained for backwards compatibility.
    ///
    /// Prefer `new_with_config` which allows specifying the
    /// timezone and unit via [`ConfigOptions`]. This helper mirrors the
    /// defaults of `ConfigOptions::default()`.
    pub fn new() -> Self {
        Self::new_with_config(&ConfigOptions::default())
    }

    /// The time zone is `datafusion.execution.time_zone` and the unit of the
    /// result `datafusion.execution.default_timestamp_unit`.
    pub fn new_with_config(config: &ConfigOptions) -> Self {
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
            timezone: config
                .execution
                .time_zone
                .as_ref()
                .map(|tz| Arc::from(tz.as_str())),
            unit: config.execution.default_timestamp_unit.into(),
        }
    }
}

/// The number of `unit`s in a second.
fn units_per_second(unit: TimeUnit) -> i64 {
    match unit {
        Second => 1,
        Millisecond => 1_000,
        Microsecond => 1_000_000,
        Nanosecond => 1_000_000_000,
    }
}

/// Reinterprets an `Int64` of `unit`s since the epoch as a timestamp.
fn int64_to_timestamp(
    value: &ColumnarValue,
    unit: TimeUnit,
    tz: Option<Arc<str>>,
) -> Result<ColumnarValue> {
    value.cast_to(&Timestamp(unit, tz), None)
}

/// Seconds, with a fraction, to a timestamp in `unit`. A fraction finer than the
/// unit is truncated toward zero, and a value out of range saturates, as the
/// nanosecond conversion did.
fn float_to_timestamp(
    arg: &ColumnarValue,
    unit: TimeUnit,
    tz: Option<Arc<str>>,
) -> Result<ColumnarValue> {
    let factor = units_per_second(unit) as f64;
    let units = match arg {
        ColumnarValue::Scalar(ScalarValue::Float16(v)) => ColumnarValue::Scalar(
            ScalarValue::Int64(v.map(|v| (v.to_f64() * factor) as i64)),
        ),
        ColumnarValue::Scalar(ScalarValue::Float32(v)) => ColumnarValue::Scalar(
            ScalarValue::Int64(v.map(|v| (v as f64 * factor) as i64)),
        ),
        ColumnarValue::Scalar(ScalarValue::Float64(v)) => {
            ColumnarValue::Scalar(ScalarValue::Int64(v.map(|v| (v * factor) as i64)))
        }
        ColumnarValue::Array(arr) => {
            let units: Int64Array = match arr.data_type() {
                Float16 => downcast_arg!(arr, Float16Array)
                    .unary::<_, Int64Type>(|x| (x.to_f64() * factor) as i64),
                Float32 => downcast_arg!(arr, Float32Array)
                    .unary::<_, Int64Type>(|x| (x as f64 * factor) as i64),
                Float64 => downcast_arg!(arr, Float64Array)
                    .unary::<_, Int64Type>(|x| (x * factor) as i64),
                other => return exec_err!("Invalid {other} value for to_timestamp"),
            };
            ColumnarValue::Array(Arc::new(units) as ArrayRef)
        }
        _ => {
            return exec_err!("Invalid {} value for to_timestamp", arg.data_type());
        }
    };
    int64_to_timestamp(&units, unit, tz)
}

fn unit_name(unit: TimeUnit) -> &'static str {
    match unit {
        Second => "seconds",
        Millisecond => "milliseconds",
        Microsecond => "microseconds",
        Nanosecond => "nanoseconds",
    }
}

/// Converts a decimal of seconds to `unit`s, truncating toward zero.
fn decimal_to_timestamp_units(value: i128, scale: i8, unit: TimeUnit) -> Result<i64> {
    let digits = units_per_second(unit).ilog10() as i16;
    let exponent = digits - scale as i16;
    let overflow = || {
        exec_datafusion_err!(
            "Decimal value {value} with scale {scale} overflows timestamp {}",
            unit_name(unit)
        )
    };
    let power = 10_i128
        .checked_pow(exponent.unsigned_abs() as u32)
        .ok_or_else(overflow)?;

    let units = if exponent >= 0 {
        value.checked_mul(power).ok_or_else(overflow)?
    } else {
        value / power
    };

    i64::try_from(units).map_err(|_| overflow())
}

fn decimal128_to_timestamp(
    arg: &ColumnarValue,
    unit: TimeUnit,
    tz: Option<Arc<str>>,
) -> Result<ColumnarValue> {
    let units = match arg {
        ColumnarValue::Scalar(ScalarValue::Decimal128(value, _, scale)) => {
            let value = value
                .map(|value| decimal_to_timestamp_units(value, *scale, unit))
                .transpose()?;
            ColumnarValue::Scalar(ScalarValue::Int64(value))
        }
        ColumnarValue::Array(arr) => {
            let decimal_arr = downcast_arg!(arr, Decimal128Array);
            let scale = decimal_arr.scale();
            let units: Int64Array = decimal_arr
                .iter()
                .map(|v| {
                    v.map(|val| decimal_to_timestamp_units(val, scale, unit))
                        .transpose()
                })
                .collect::<Result<_>>()?;
            ColumnarValue::Array(Arc::new(units))
        }
        _ => return exec_err!("Invalid Decimal128 value for to_timestamp"),
    };
    int64_to_timestamp(&units, unit, tz)
}

/// to_timestamp SQL function
///
/// Note: `to_timestamp` returns `Timestamp(Nanosecond)` (or the unit of
/// `datafusion.execution.default_timestamp_unit`) though its arguments are interpreted as **seconds**.
/// With nanoseconds, the supported range for integer input is between `-9223372037` and `9223372036`.
/// Supported range for string input is between `1677-09-21T00:12:44.0` and `2262-04-11T23:47:16.0`.
/// Please use `to_timestamp_seconds` for the input outside of supported bounds.
/// Macro to generate the with_updated_config method for ToTimestamp* functions.
macro_rules! impl_with_updated_config {
    () => {
        fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
            Some(Self::new_with_config(config).into())
        }
    };
}

impl ScalarUDFImpl for ToTimestampFunc {
    fn name(&self) -> &str {
        "to_timestamp"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(Timestamp(self.unit, self.timezone.clone()))
    }

    impl_with_updated_config!();

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { args, .. } = args;

        if args.is_empty() {
            return exec_err!(
                "to_timestamp function requires 1 or more arguments, got {}",
                args.len()
            );
        }

        // validate that any args after the first one are Utf8
        if args.len() > 1 {
            validate_data_types(&args, "to_timestamp")?;
        }

        let tz = self.timezone.clone();
        let unit = self.unit;

        match args[0].data_type() {
            Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64 => args[0]
                .cast_to(&Timestamp(Second, None), None)?
                .cast_to(&Timestamp(unit, tz), None),
            Null | Timestamp(_, _) => args[0].cast_to(&Timestamp(unit, tz), None),
            Float16 | Float32 | Float64 => float_to_timestamp(&args[0], unit, tz),
            Decimal32(_, _) | Decimal64(_, _) | Decimal256(_, _) => {
                let arg =
                    args[0].cast_to(&Decimal128(DECIMAL128_MAX_PRECISION, 9), None)?;
                decimal128_to_timestamp(&arg, unit, tz)
            }
            Decimal128(_, _) => decimal128_to_timestamp(&args[0], unit, tz),
            Utf8View | LargeUtf8 | Utf8 => match unit {
                Second => to_timestamp_impl::<TimestampSecondType>(
                    &args,
                    "to_timestamp",
                    tz.as_ref(),
                ),
                Millisecond => to_timestamp_impl::<TimestampMillisecondType>(
                    &args,
                    "to_timestamp",
                    tz.as_ref(),
                ),
                Microsecond => to_timestamp_impl::<TimestampMicrosecondType>(
                    &args,
                    "to_timestamp",
                    tz.as_ref(),
                ),
                Nanosecond => to_timestamp_impl::<TimestampNanosecondType>(
                    &args,
                    "to_timestamp",
                    tz.as_ref(),
                ),
            },
            other => {
                exec_err!("Unsupported data type {other} for function to_timestamp")
            }
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

impl ScalarUDFImpl for ToTimestampSecondsFunc {
    fn name(&self) -> &str {
        "to_timestamp_seconds"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(Timestamp(Second, self.timezone.clone()))
    }

    impl_with_updated_config!();

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { args, .. } = args;

        if args.is_empty() {
            return exec_err!(
                "to_timestamp_seconds function requires 1 or more arguments, got {}",
                args.len()
            );
        }

        // validate that any args after the first one are Utf8
        if args.len() > 1 {
            validate_data_types(&args, "to_timestamp")?;
        }

        let tz = self.timezone.clone();

        match args[0].data_type() {
            Null
            | Int8
            | Int16
            | Int32
            | Int64
            | UInt8
            | UInt16
            | UInt32
            | UInt64
            | Timestamp(_, _)
            | Decimal32(_, _)
            | Decimal64(_, _)
            | Decimal128(_, _)
            | Decimal256(_, _) => args[0].cast_to(&Timestamp(Second, tz), None),
            Float16 | Float32 | Float64 => args[0]
                .cast_to(&Int64, None)?
                .cast_to(&Timestamp(Second, tz), None),
            Utf8View | LargeUtf8 | Utf8 => to_timestamp_impl::<TimestampSecondType>(
                &args,
                "to_timestamp_seconds",
                self.timezone.as_ref(),
            ),
            other => {
                exec_err!(
                    "Unsupported data type {} for function to_timestamp_seconds",
                    other
                )
            }
        }
    }

    fn output_ordering(&self, input: &[ExprProperties]) -> Result<SortProperties> {
        Ok(if is_integer_input(input) {
            input[0].sort_properties
        } else {
            SortProperties::Unordered
        })
    }

    fn preserves_lex_ordering(&self, input: &[ExprProperties]) -> Result<bool> {
        Ok(is_integer_input(input))
    }

    fn strictly_order_preserving(&self, input: &[ExprProperties]) -> Result<bool> {
        // A lossless cast cannot restore strictness lost by its input.
        Ok(is_integer_input(input) && input[0].strictly_order_preserving)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

impl ScalarUDFImpl for ToTimestampMillisFunc {
    fn name(&self) -> &str {
        "to_timestamp_millis"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(Timestamp(Millisecond, self.timezone.clone()))
    }

    impl_with_updated_config!();

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { args, .. } = args;

        if args.is_empty() {
            return exec_err!(
                "to_timestamp_millis function requires 1 or more arguments, got {}",
                args.len()
            );
        }

        // validate that any args after the first one are Utf8
        if args.len() > 1 {
            validate_data_types(&args, "to_timestamp")?;
        }

        match args[0].data_type() {
            Null
            | Int8
            | Int16
            | Int32
            | Int64
            | UInt8
            | UInt16
            | UInt32
            | UInt64
            | Timestamp(_, _)
            | Decimal32(_, _)
            | Decimal64(_, _)
            | Decimal128(_, _)
            | Decimal256(_, _) => {
                args[0].cast_to(&Timestamp(Millisecond, self.timezone.clone()), None)
            }
            Float16 | Float32 | Float64 => args[0]
                .cast_to(&Int64, None)?
                .cast_to(&Timestamp(Millisecond, self.timezone.clone()), None),
            Utf8View | LargeUtf8 | Utf8 => to_timestamp_impl::<TimestampMillisecondType>(
                &args,
                "to_timestamp_millis",
                self.timezone.as_ref(),
            ),
            other => {
                exec_err!(
                    "Unsupported data type {} for function to_timestamp_millis",
                    other
                )
            }
        }
    }

    fn output_ordering(&self, input: &[ExprProperties]) -> Result<SortProperties> {
        Ok(if is_integer_input(input) {
            input[0].sort_properties
        } else {
            SortProperties::Unordered
        })
    }

    fn preserves_lex_ordering(&self, input: &[ExprProperties]) -> Result<bool> {
        Ok(is_integer_input(input))
    }

    fn strictly_order_preserving(&self, input: &[ExprProperties]) -> Result<bool> {
        // A lossless cast cannot restore strictness lost by its input.
        Ok(is_integer_input(input) && input[0].strictly_order_preserving)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

impl ScalarUDFImpl for ToTimestampMicrosFunc {
    fn name(&self) -> &str {
        "to_timestamp_micros"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(Timestamp(Microsecond, self.timezone.clone()))
    }

    impl_with_updated_config!();

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { args, .. } = args;

        if args.is_empty() {
            return exec_err!(
                "to_timestamp_micros function requires 1 or more arguments, got {}",
                args.len()
            );
        }

        // validate that any args after the first one are Utf8
        if args.len() > 1 {
            validate_data_types(&args, "to_timestamp")?;
        }

        match args[0].data_type() {
            Null
            | Int8
            | Int16
            | Int32
            | Int64
            | UInt8
            | UInt16
            | UInt32
            | UInt64
            | Timestamp(_, _)
            | Decimal32(_, _)
            | Decimal64(_, _)
            | Decimal128(_, _)
            | Decimal256(_, _) => {
                args[0].cast_to(&Timestamp(Microsecond, self.timezone.clone()), None)
            }
            Float16 | Float32 | Float64 => args[0]
                .cast_to(&Int64, None)?
                .cast_to(&Timestamp(Microsecond, self.timezone.clone()), None),
            Utf8View | LargeUtf8 | Utf8 => to_timestamp_impl::<TimestampMicrosecondType>(
                &args,
                "to_timestamp_micros",
                self.timezone.as_ref(),
            ),
            other => {
                exec_err!(
                    "Unsupported data type {} for function to_timestamp_micros",
                    other
                )
            }
        }
    }

    fn output_ordering(&self, input: &[ExprProperties]) -> Result<SortProperties> {
        Ok(if is_integer_input(input) {
            input[0].sort_properties
        } else {
            SortProperties::Unordered
        })
    }

    fn preserves_lex_ordering(&self, input: &[ExprProperties]) -> Result<bool> {
        Ok(is_integer_input(input))
    }

    fn strictly_order_preserving(&self, input: &[ExprProperties]) -> Result<bool> {
        // A lossless cast cannot restore strictness lost by its input.
        Ok(is_integer_input(input) && input[0].strictly_order_preserving)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

impl ScalarUDFImpl for ToTimestampNanosFunc {
    fn name(&self) -> &str {
        "to_timestamp_nanos"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(Timestamp(Nanosecond, self.timezone.clone()))
    }

    impl_with_updated_config!();

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { args, .. } = args;

        if args.is_empty() {
            return exec_err!(
                "to_timestamp_nanos function requires 1 or more arguments, got {}",
                args.len()
            );
        }

        // validate that any args after the first one are Utf8
        if args.len() > 1 {
            validate_data_types(&args, "to_timestamp")?;
        }

        match args[0].data_type() {
            Null
            | Int8
            | Int16
            | Int32
            | Int64
            | UInt8
            | UInt16
            | UInt32
            | UInt64
            | Timestamp(_, _)
            | Decimal32(_, _)
            | Decimal64(_, _)
            | Decimal128(_, _)
            | Decimal256(_, _) => {
                args[0].cast_to(&Timestamp(Nanosecond, self.timezone.clone()), None)
            }
            Float16 | Float32 | Float64 => args[0]
                .cast_to(&Int64, None)?
                .cast_to(&Timestamp(Nanosecond, self.timezone.clone()), None),
            Utf8View | LargeUtf8 | Utf8 => to_timestamp_impl::<TimestampNanosecondType>(
                &args,
                "to_timestamp_nanos",
                self.timezone.as_ref(),
            ),
            other => {
                exec_err!(
                    "Unsupported data type {} for function to_timestamp_nanos",
                    other
                )
            }
        }
    }

    fn output_ordering(&self, input: &[ExprProperties]) -> Result<SortProperties> {
        Ok(if is_integer_input(input) {
            input[0].sort_properties
        } else {
            SortProperties::Unordered
        })
    }

    fn preserves_lex_ordering(&self, input: &[ExprProperties]) -> Result<bool> {
        Ok(is_integer_input(input))
    }

    fn strictly_order_preserving(&self, input: &[ExprProperties]) -> Result<bool> {
        // A lossless cast cannot restore strictness lost by its input.
        Ok(is_integer_input(input) && input[0].strictly_order_preserving)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

/// The single-argument integer form casts the value to `Timestamp(unit, tz)`
/// unchanged: one-to-one, order-preserving, and nulls map to nulls.
/// Strict ordering of the full expression still depends on the input expression.
fn is_integer_input(input: &[ExprProperties]) -> bool {
    matches!(input, [value] if value.range.data_type().is_integer())
}

fn to_timestamp_impl<T: ArrowTimestampType + ScalarType<i64>>(
    args: &[ColumnarValue],
    name: &str,
    timezone: Option<&Arc<str>>,
) -> Result<ColumnarValue> {
    let tz = match timezone {
        Some(tz) => Some(tz.parse::<Tz>()?),
        None => None,
    };

    match args.len() {
        1 => handle::<T, _>(
            args,
            move |s| string_to_timestamp_with_timezone(T::UNIT, tz.as_ref(), s),
            name,
            &Timestamp(T::UNIT, timezone.cloned()),
        ),
        n if n >= 2 => handle_multiple::<T, _, _>(
            args,
            move |s, format| {
                string_to_timestamp_formatted_with_timezone(
                    T::UNIT,
                    tz.as_ref(),
                    s,
                    format,
                )
            },
            |n| n,
            name,
            &Timestamp(T::UNIT, timezone.cloned()),
        ),
        _ => exec_err!("Unsupported 0 argument count for function {name}"),
    }
}

#[cfg(test)]
mod tests {

    use arrow::array::AsArray;
    use arrow::array::types::Int64Type;
    use arrow::array::{
        Array, PrimitiveArray, TimestampMicrosecondArray, TimestampMillisecondArray,
        TimestampNanosecondArray, TimestampSecondArray,
    };
    use arrow::array::{
        ArrayRef, Int64Array, LargeStringArray, StringArray, StringBuilder,
        StringViewArray,
    };
    use arrow::datatypes::{Field, TimeUnit};
    use chrono::{DateTime, FixedOffset, Utc};
    use datafusion_common::{DataFusionError, assert_contains};
    use datafusion_expr::ScalarFunctionImplementation;

    use super::*;

    fn to_timestamp(args: &[ColumnarValue]) -> Result<ColumnarValue> {
        let timezone: Option<Arc<str>> = Some("UTC".into());
        to_timestamp_impl::<TimestampNanosecondType>(
            args,
            "to_timestamp",
            timezone.as_ref(),
        )
    }

    /// to_timestamp_millis SQL function
    fn to_timestamp_millis(args: &[ColumnarValue]) -> Result<ColumnarValue> {
        let timezone: Option<Arc<str>> = Some("UTC".into());
        to_timestamp_impl::<TimestampMillisecondType>(
            args,
            "to_timestamp_millis",
            timezone.as_ref(),
        )
    }

    /// to_timestamp_micros SQL function
    fn to_timestamp_micros(args: &[ColumnarValue]) -> Result<ColumnarValue> {
        let timezone: Option<Arc<str>> = Some("UTC".into());
        to_timestamp_impl::<TimestampMicrosecondType>(
            args,
            "to_timestamp_micros",
            timezone.as_ref(),
        )
    }

    /// to_timestamp_nanos SQL function
    fn to_timestamp_nanos(args: &[ColumnarValue]) -> Result<ColumnarValue> {
        let timezone: Option<Arc<str>> = Some("UTC".into());
        to_timestamp_impl::<TimestampNanosecondType>(
            args,
            "to_timestamp_nanos",
            timezone.as_ref(),
        )
    }

    /// to_timestamp_seconds SQL function
    fn to_timestamp_seconds(args: &[ColumnarValue]) -> Result<ColumnarValue> {
        let timezone: Option<Arc<str>> = Some("UTC".into());
        to_timestamp_impl::<TimestampSecondType>(
            args,
            "to_timestamp_seconds",
            timezone.as_ref(),
        )
    }

    fn udfs_and_timeunit() -> Vec<(Box<dyn ScalarUDFImpl>, TimeUnit)> {
        let udfs: Vec<(Box<dyn ScalarUDFImpl>, TimeUnit)> = vec![
            (
                Box::new(ToTimestampFunc::new_with_config(&ConfigOptions::default())),
                Nanosecond,
            ),
            (
                Box::new(ToTimestampSecondsFunc::new_with_config(
                    &ConfigOptions::default(),
                )),
                Second,
            ),
            (
                Box::new(ToTimestampMillisFunc::new_with_config(
                    &ConfigOptions::default(),
                )),
                Millisecond,
            ),
            (
                Box::new(ToTimestampMicrosFunc::new_with_config(
                    &ConfigOptions::default(),
                )),
                Microsecond,
            ),
            (
                Box::new(ToTimestampNanosFunc::new_with_config(
                    &ConfigOptions::default(),
                )),
                Nanosecond,
            ),
        ];
        udfs
    }

    #[test]
    fn to_timestamp_arrays_and_nulls() -> Result<()> {
        // ensure that arrow array implementation is wired up and handles nulls correctly

        let mut string_builder = StringBuilder::with_capacity(2, 1024);
        let mut ts_builder = TimestampNanosecondArray::builder(2);

        string_builder.append_value("2020-09-08T13:42:29.190855");
        ts_builder.append_value(1599572549190855000);

        string_builder.append_null();
        ts_builder.append_null();
        // the test helpers above configure "UTC" as the execution timezone
        let expected = ts_builder.finish().with_timezone("UTC");
        let expected_timestamps = &expected as &dyn Array;

        let string_array =
            ColumnarValue::Array(Arc::new(string_builder.finish()) as ArrayRef);
        let parsed_timestamps = to_timestamp(&[string_array])
            .expect("that to_timestamp parsed values without error");
        if let ColumnarValue::Array(parsed_array) = parsed_timestamps {
            assert_eq!(parsed_array.len(), 2);
            assert_eq!(expected_timestamps, parsed_array.as_ref());
        } else {
            panic!("Expected a columnar array")
        }
        Ok(())
    }

    #[test]
    fn to_timestamp_decimal128_overflow_returns_error() {
        let value = "99999999999999999999999999999999999999"
            .parse::<i128>()
            .unwrap();
        let err = decimal128_to_timestamp(
            &ColumnarValue::Scalar(ScalarValue::Decimal128(Some(value), 38, 0)),
            Nanosecond,
            None,
        )
        .unwrap_err()
        .to_string();

        assert_contains!(err, "overflows timestamp nanoseconds");
    }

    #[test]
    fn to_timestamp_decimal128_array_overflow_returns_error() {
        let value = "99999999999999999999999999999999999999"
            .parse::<i128>()
            .unwrap();
        let array = Decimal128Array::from(vec![Some(value)])
            .with_precision_and_scale(38, 0)
            .unwrap();
        let err = decimal128_to_timestamp(
            &ColumnarValue::Array(Arc::new(array)),
            Nanosecond,
            None,
        )
        .unwrap_err()
        .to_string();

        assert_contains!(err, "overflows timestamp nanoseconds");
    }

    #[test]
    fn to_timestamp_with_formats_arrays_and_nulls() -> Result<()> {
        // ensure that arrow array implementation is wired up and handles nulls correctly

        let mut date_string_builder = StringBuilder::with_capacity(2, 1024);
        let mut format1_builder = StringBuilder::with_capacity(2, 1024);
        let mut format2_builder = StringBuilder::with_capacity(2, 1024);
        let mut format3_builder = StringBuilder::with_capacity(2, 1024);
        let mut ts_builder = TimestampNanosecondArray::builder(2);

        date_string_builder.append_null();
        format1_builder.append_null();
        format2_builder.append_null();
        format3_builder.append_null();
        ts_builder.append_null();

        date_string_builder.append_value("2020-09-08T13:42:29.19085Z");
        format1_builder.append_value("%s");
        format2_builder.append_value("%c");
        format3_builder.append_value("%+");
        ts_builder.append_value(1599572549190850000);

        // the test helpers above configure "UTC" as the execution timezone
        let expected = ts_builder.finish().with_timezone("UTC");
        let expected_timestamps = &expected as &dyn Array;

        let string_array = [
            ColumnarValue::Array(Arc::new(date_string_builder.finish()) as ArrayRef),
            ColumnarValue::Array(Arc::new(format1_builder.finish()) as ArrayRef),
            ColumnarValue::Array(Arc::new(format2_builder.finish()) as ArrayRef),
            ColumnarValue::Array(Arc::new(format3_builder.finish()) as ArrayRef),
        ];
        let parsed_timestamps = to_timestamp(&string_array)
            .expect("that to_timestamp with format args parsed values without error");
        if let ColumnarValue::Array(parsed_array) = parsed_timestamps {
            assert_eq!(parsed_array.len(), 2);
            assert_eq!(expected_timestamps, parsed_array.as_ref());
        } else {
            panic!("Expected a columnar array")
        }
        Ok(())
    }

    #[test]
    fn to_timestamp_respects_execution_timezone() -> Result<()> {
        let udfs = udfs_and_timeunit();

        let mut options = ConfigOptions::default();
        options.execution.time_zone = Some("-05:00".parse().unwrap());

        let time_zone: Option<Arc<str>> = options
            .execution
            .time_zone
            .as_ref()
            .map(|tz| Arc::from(tz.as_str()));

        for (udf, time_unit) in udfs {
            let field = Field::new("arg", Utf8, true).into();

            let args = ScalarFunctionArgs {
                args: vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                    "2020-09-08T13:42:29".to_string(),
                )))],
                arg_fields: vec![field],
                number_rows: 1,
                return_field: Field::new(
                    "f",
                    Timestamp(time_unit, Some("-05:00".into())),
                    true,
                )
                .into(),
                config_options: Arc::new(options.clone()),
            };

            let result = udf
                .with_updated_config(&options.clone())
                .unwrap()
                .invoke_with_args(args)?;
            let result = match time_unit {
                Second => {
                    let ColumnarValue::Scalar(ScalarValue::TimestampSecond(
                        Some(value),
                        tz,
                    )) = result
                    else {
                        panic!("expected scalar timestamp");
                    };

                    assert_eq!(tz, time_zone);

                    value
                }
                Millisecond => {
                    let ColumnarValue::Scalar(ScalarValue::TimestampMillisecond(
                        Some(value),
                        tz,
                    )) = result
                    else {
                        panic!("expected scalar timestamp");
                    };

                    assert_eq!(tz, time_zone);

                    value
                }
                Microsecond => {
                    let ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(
                        Some(value),
                        tz,
                    )) = result
                    else {
                        panic!("expected scalar timestamp");
                    };

                    assert_eq!(tz, time_zone);

                    value
                }
                Nanosecond => {
                    let ColumnarValue::Scalar(ScalarValue::TimestampNanosecond(
                        Some(value),
                        tz,
                    )) = result
                    else {
                        panic!("expected scalar timestamp");
                    };

                    assert_eq!(tz, time_zone);

                    value
                }
            };

            let scale = match time_unit {
                Second => 1_000_000_000,
                Millisecond => 1_000_000,
                Microsecond => 1_000,
                Nanosecond => 1,
            };

            let offset = FixedOffset::west_opt(5 * 3600).unwrap();
            let result = Some(
                DateTime::<Utc>::from_timestamp_nanos(result * scale)
                    .with_timezone(&offset)
                    .to_string(),
            );

            assert_eq!(result, Some("2020-09-08 13:42:29 -05:00".to_string()));
        }

        Ok(())
    }

    /// An array result must be annotated with the same timezone that
    /// `return_type` advertises, otherwise execution fails when the column is
    /// materialized. See <https://github.com/apache/datafusion/issues/24632>.
    #[test]
    fn to_timestamp_array_respects_execution_timezone() -> Result<()> {
        let mut options = ConfigOptions::default();
        options.execution.time_zone = Some("-05:00".parse().unwrap());

        // every string array flavor `handle`/`handle_multiple` dispatch on
        let string_arrays: [fn(Vec<&str>) -> ArrayRef; 3] = [
            |values| Arc::new(StringArray::from(values)) as ArrayRef,
            |values| Arc::new(LargeStringArray::from(values)) as ArrayRef,
            |values| Arc::new(StringViewArray::from(values)) as ArrayRef,
        ];

        for (udf, time_unit) in udfs_and_timeunit() {
            let udf = udf.with_updated_config(&options).unwrap();
            let expected = udf.return_type(&[Utf8])?;
            assert_eq!(expected, Timestamp(time_unit, Some("-05:00".into())));

            for string_array in string_arrays {
                // both the single argument and the explicit format overloads
                for args in [
                    vec![ColumnarValue::Array(string_array(vec![
                        "2020-09-08T13:42:29",
                    ]))],
                    vec![
                        ColumnarValue::Array(string_array(vec!["2020-09-08 13:42:29"])),
                        ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                            "%Y-%m-%d %H:%M:%S".to_string(),
                        ))),
                    ],
                ] {
                    let arg_fields = args
                        .iter()
                        .map(|arg| Field::new("arg", arg.data_type(), true).into())
                        .collect();
                    let result = udf.invoke_with_args(ScalarFunctionArgs {
                        args,
                        arg_fields,
                        number_rows: 1,
                        return_field: Field::new("f", expected.clone(), true).into(),
                        config_options: Arc::new(options.clone()),
                    })?;

                    let ColumnarValue::Array(array) = result else {
                        panic!("expected an array result");
                    };
                    assert_eq!(array.data_type(), &expected);
                }
            }
        }

        Ok(())
    }

    #[test]
    fn to_timestamp_formats_respects_execution_timezone() -> Result<()> {
        let udfs = udfs_and_timeunit();

        let mut options = ConfigOptions::default();
        options.execution.time_zone = Some("-05:00".parse().unwrap());

        let time_zone: Option<Arc<str>> = options
            .execution
            .time_zone
            .as_ref()
            .map(|tz| Arc::from(tz.as_str()));

        let expr_field = Field::new("arg", Utf8, true).into();
        let format_field: Arc<Field> = Field::new("fmt", Utf8, true).into();

        for (udf, time_unit) in udfs {
            for (value, format, expected_str) in [
                (
                    "2020-09-08 09:42:29 -05:00",
                    "%Y-%m-%d %H:%M:%S %z",
                    Some("2020-09-08 09:42:29 -05:00"),
                ),
                (
                    "2020-09-08T13:42:29Z",
                    "%+",
                    Some("2020-09-08 08:42:29 -05:00"),
                ),
                (
                    "2020-09-08 13:42:29 UTC",
                    "%Y-%m-%d %H:%M:%S %Z",
                    Some("2020-09-08 08:42:29 -05:00"),
                ),
                (
                    "+0000 2024-01-01 12:00:00",
                    "%z %Y-%m-%d %H:%M:%S",
                    Some("2024-01-01 07:00:00 -05:00"),
                ),
                (
                    "20200908134229+0100",
                    "%Y%m%d%H%M%S%z",
                    Some("2020-09-08 07:42:29 -05:00"),
                ),
                (
                    "2020-09-08+0230 13:42",
                    "%Y-%m-%d%z %H:%M",
                    Some("2020-09-08 06:12:00 -05:00"),
                ),
            ] {
                let args = ScalarFunctionArgs {
                    args: vec![
                        ColumnarValue::Scalar(ScalarValue::Utf8(Some(value.to_string()))),
                        ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                            format.to_string(),
                        ))),
                    ],
                    arg_fields: vec![Arc::clone(&expr_field), Arc::clone(&format_field)],
                    number_rows: 1,
                    return_field: Field::new(
                        "f",
                        Timestamp(time_unit, Some("-05:00".into())),
                        true,
                    )
                    .into(),
                    config_options: Arc::new(options.clone()),
                };
                let result = udf
                    .with_updated_config(&options.clone())
                    .unwrap()
                    .invoke_with_args(args)?;
                let result = match time_unit {
                    Second => {
                        let ColumnarValue::Scalar(ScalarValue::TimestampSecond(
                            Some(value),
                            tz,
                        )) = result
                        else {
                            panic!("expected scalar timestamp");
                        };

                        assert_eq!(tz, time_zone);

                        value
                    }
                    Millisecond => {
                        let ColumnarValue::Scalar(ScalarValue::TimestampMillisecond(
                            Some(value),
                            tz,
                        )) = result
                        else {
                            panic!("expected scalar timestamp");
                        };

                        assert_eq!(tz, time_zone);

                        value
                    }
                    Microsecond => {
                        let ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(
                            Some(value),
                            tz,
                        )) = result
                        else {
                            panic!("expected scalar timestamp");
                        };

                        assert_eq!(tz, time_zone);

                        value
                    }
                    Nanosecond => {
                        let ColumnarValue::Scalar(ScalarValue::TimestampNanosecond(
                            Some(value),
                            tz,
                        )) = result
                        else {
                            panic!("expected scalar timestamp");
                        };

                        assert_eq!(tz, time_zone);

                        value
                    }
                };

                let scale = match time_unit {
                    Second => 1_000_000_000,
                    Millisecond => 1_000_000,
                    Microsecond => 1_000,
                    Nanosecond => 1,
                };
                let offset = FixedOffset::west_opt(5 * 3600).unwrap();
                let result = Some(
                    DateTime::<Utc>::from_timestamp_nanos(result * scale)
                        .with_timezone(&offset)
                        .to_string(),
                );

                assert_eq!(result, expected_str.map(|s| s.to_string()));
            }
        }

        Ok(())
    }

    #[test]
    fn to_timestamp_invalid_input_type() -> Result<()> {
        // pass the wrong type of input array to to_timestamp and test
        // that we get an error.

        let mut builder = Int64Array::builder(1);
        builder.append_value(1);
        let int64array = ColumnarValue::Array(Arc::new(builder.finish()));

        let expected_err =
            "Execution error: Unsupported data type Int64 for function to_timestamp";
        match to_timestamp(&[int64array]) {
            Ok(_) => panic!("Expected error but got success"),
            Err(e) => {
                assert!(
                    e.to_string().contains(expected_err),
                    "Can not find expected error '{expected_err}'. Actual error '{e}'"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn to_timestamp_with_formats_invalid_input_type() -> Result<()> {
        // pass the wrong type of input array to to_timestamp and test
        // that we get an error.

        let mut builder = Int64Array::builder(1);
        builder.append_value(1);
        let int64array = [
            ColumnarValue::Array(Arc::new(builder.finish())),
            ColumnarValue::Array(Arc::new(builder.finish())),
        ];

        let expected_err =
            "Execution error: Unsupported data type Int64 for function to_timestamp";
        match to_timestamp(&int64array) {
            Ok(_) => panic!("Expected error but got success"),
            Err(e) => {
                assert!(
                    e.to_string().contains(expected_err),
                    "Can not find expected error '{expected_err}'. Actual error '{e}'"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn to_timestamp_with_unparsable_data() -> Result<()> {
        let mut date_string_builder = StringBuilder::with_capacity(2, 1024);

        date_string_builder.append_null();

        date_string_builder.append_value("2020-09-08 - 13:42:29.19085Z");

        let string_array =
            ColumnarValue::Array(Arc::new(date_string_builder.finish()) as ArrayRef);

        let expected_err = "Arrow error: Parser error: Error parsing timestamp from '2020-09-08 - 13:42:29.19085Z': error parsing time";
        match to_timestamp(&[string_array]) {
            Ok(_) => panic!("Expected error but got success"),
            Err(e) => {
                assert!(
                    e.to_string().contains(expected_err),
                    "Can not find expected error '{expected_err}'. Actual error '{e}'"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn to_timestamp_with_invalid_tz() -> Result<()> {
        let mut date_string_builder = StringBuilder::with_capacity(2, 1024);

        date_string_builder.append_null();

        date_string_builder.append_value("2020-09-08T13:42:29ZZ");

        let string_array =
            ColumnarValue::Array(Arc::new(date_string_builder.finish()) as ArrayRef);

        let expected_err = "Arrow error: Parser error: Invalid timezone \"ZZ\": failed to parse timezone";
        match to_timestamp(&[string_array]) {
            Ok(_) => panic!("Expected error but got success"),
            Err(e) => {
                assert!(
                    e.to_string().contains(expected_err),
                    "Can not find expected error '{expected_err}'. Actual error '{e}'"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn to_timestamp_with_no_matching_formats() -> Result<()> {
        let mut date_string_builder = StringBuilder::with_capacity(2, 1024);
        let mut format1_builder = StringBuilder::with_capacity(2, 1024);
        let mut format2_builder = StringBuilder::with_capacity(2, 1024);
        let mut format3_builder = StringBuilder::with_capacity(2, 1024);

        date_string_builder.append_null();
        format1_builder.append_null();
        format2_builder.append_null();
        format3_builder.append_null();

        date_string_builder.append_value("2020-09-08T13:42:29.19085Z");
        format1_builder.append_value("%s");
        format2_builder.append_value("%c");
        format3_builder.append_value("%H:%M:%S");

        let string_array = [
            ColumnarValue::Array(Arc::new(date_string_builder.finish()) as ArrayRef),
            ColumnarValue::Array(Arc::new(format1_builder.finish()) as ArrayRef),
            ColumnarValue::Array(Arc::new(format2_builder.finish()) as ArrayRef),
            ColumnarValue::Array(Arc::new(format3_builder.finish()) as ArrayRef),
        ];

        let expected_err = "Execution error: Error parsing timestamp from '2020-09-08T13:42:29.19085Z' using format '%H:%M:%S': input contains invalid characters";
        match to_timestamp(&string_array) {
            Ok(_) => panic!("Expected error but got success"),
            Err(e) => {
                assert!(
                    e.to_string().contains(expected_err),
                    "Can not find expected error '{expected_err}'. Actual error '{e}'"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn string_to_timestamp_formatted() {
        // Explicit timezone
        assert_eq!(
            1599572549190855000,
            parse_timestamp_formatted("2020-09-08T13:42:29.190855+00:00", "%+").unwrap()
        );
        assert_eq!(
            1599572549190855000,
            parse_timestamp_formatted("2020-09-08T13:42:29.190855Z", "%+").unwrap()
        );
        assert_eq!(
            1599572549000000000,
            parse_timestamp_formatted("2020-09-08T13:42:29Z", "%+").unwrap()
        ); // no fractional part
        assert_eq!(
            1599590549190855000,
            parse_timestamp_formatted("2020-09-08T13:42:29.190855-05:00", "%+").unwrap()
        );
        assert_eq!(
            1599590549000000000,
            parse_timestamp_formatted("1599590549", "%s").unwrap()
        );
        assert_eq!(
            1599572549000000000,
            parse_timestamp_formatted("09-08-2020 13/42/29", "%m-%d-%Y %H/%M/%S")
                .unwrap()
        );
        assert_eq!(
            1642896000000000000,
            parse_timestamp_formatted("2022-01-23", "%Y-%m-%d").unwrap()
        );
    }

    #[test]
    fn string_to_timestamp_in_each_unit() {
        let utc: Tz = "UTC".parse().unwrap();
        let units = [(Second, 1), (Millisecond, 1_000), (Microsecond, 1_000_000)];

        // Outside the nanosecond range, so not reachable through nanoseconds
        for (s, secs) in [
            ("1000-01-01T00:00:00", -30610224000_i64),
            ("1000-01-01T01:00:00+01:00", -30610224000),
            ("3000-01-01T00:00:00Z", 32503680000),
        ] {
            for (unit, per_second) in units {
                assert_eq!(
                    string_to_timestamp_with_timezone(unit, Some(&utc), s).unwrap(),
                    secs * per_second,
                    "{s} in {unit:?}"
                );
            }
        }

        // The name of the time zone applies to a string without an offset
        let new_york: Tz = "America/New_York".parse().unwrap();
        assert_eq!(
            string_to_timestamp_with_timezone(
                Microsecond,
                Some(&new_york),
                "3000-01-01T00:00:00"
            )
            .unwrap(),
            (32503680000 + 5 * 3600) * 1_000_000
        );

        // Inside the nanosecond range, the result is what dividing the
        // nanoseconds gave, including the truncation toward zero before 1970
        for s in [
            "1900-01-01T00:00:01.9999999",
            "1969-12-31T23:59:59.5",
            "2020-09-08T13:42:29.190855",
        ] {
            let nanos =
                string_to_timestamp_with_timezone(Nanosecond, Some(&utc), s).unwrap();
            for (unit, factor) in [
                (Second, 1_000_000_000),
                (Millisecond, 1_000_000),
                (Microsecond, 1_000),
            ] {
                assert_eq!(
                    string_to_timestamp_with_timezone(unit, Some(&utc), s).unwrap(),
                    nanos / factor,
                    "{s} in {unit:?}"
                );
            }
        }

        for (unit, per_second) in units {
            assert_eq!(
                string_to_timestamp_formatted_with_timezone(
                    unit,
                    Some(&utc),
                    "1000-01-01 12:00",
                    "%Y-%m-%d %H:%M"
                )
                .unwrap(),
                (-30610224000 + 12 * 3600) * per_second
            );
        }

        // Nanoseconds still have their own range, and the error says where to go
        for result in [
            string_to_timestamp_with_timezone(Nanosecond, Some(&utc), "1000-01-01"),
            string_to_timestamp_formatted_with_timezone(
                Nanosecond,
                Some(&utc),
                "1000-01-01",
                "%Y-%m-%d",
            ),
        ] {
            assert_contains!(
                result.unwrap_err().to_string(),
                "have to be between 1677-09-21T00:12:44.0 and 2262-04-11T23:47:16.854775804. Use to_timestamp_seconds, to_timestamp_millis or to_timestamp_micros"
            );
        }
    }

    fn parse_timestamp_formatted(s: &str, format: &str) -> Result<i64, DataFusionError> {
        let tz: Tz = "UTC".parse()?;
        let result =
            string_to_timestamp_formatted_with_timezone(Nanosecond, Some(&tz), s, format);
        if let Err(e) = &result {
            eprintln!("Error parsing timestamp '{s}' using format '{format}': {e:?}");
        }
        result
    }

    #[test]
    fn string_to_timestamp_formatted_invalid() {
        // Test parsing invalid formats
        let cases = [
            ("", "%Y%m%d %H%M%S", "premature end of input"),
            ("SS", "%c", "premature end of input"),
            ("Wed, 18 Feb 2015 23:16:09 GMT", "", "trailing input"),
            (
                "Wed, 18 Feb 2015 23:16:09 GMT",
                "%XX",
                "input contains invalid characters",
            ),
            (
                "Wed, 18 Feb 2015 23:16:09 GMT",
                "%Y%m%d %H%M%S",
                "input contains invalid characters",
            ),
        ];

        for (s, f, ctx) in cases {
            let expected = format!(
                "Execution error: Error parsing timestamp from '{s}' using format '{f}': {ctx}"
            );
            let actual = string_to_datetime_formatted(&Utc, s, f)
                .unwrap_err()
                .strip_backtrace();
            assert_eq!(actual, expected)
        }
    }

    #[test]
    fn string_to_timestamp_invalid_arguments() {
        // Test parsing invalid formats
        let cases = [
            ("", "%Y%m%d %H%M%S", "premature end of input"),
            ("SS", "%c", "premature end of input"),
            ("Wed, 18 Feb 2015 23:16:09 GMT", "", "trailing input"),
            (
                "Wed, 18 Feb 2015 23:16:09 GMT",
                "%XX",
                "input contains invalid characters",
            ),
            (
                "Wed, 18 Feb 2015 23:16:09 GMT",
                "%Y%m%d %H%M%S",
                "input contains invalid characters",
            ),
        ];

        for (s, f, ctx) in cases {
            let expected = format!(
                "Execution error: Error parsing timestamp from '{s}' using format '{f}': {ctx}"
            );
            let actual = string_to_datetime_formatted(&Utc, s, f)
                .unwrap_err()
                .strip_backtrace();
            assert_eq!(actual, expected)
        }
    }

    #[test]
    fn test_no_tz() {
        let udfs: Vec<Box<dyn ScalarUDFImpl>> = vec![
            Box::new(ToTimestampFunc::new_with_config(&ConfigOptions::default())),
            Box::new(ToTimestampSecondsFunc::new_with_config(
                &ConfigOptions::default(),
            )),
            Box::new(ToTimestampMillisFunc::new_with_config(
                &ConfigOptions::default(),
            )),
            Box::new(ToTimestampNanosFunc::new_with_config(
                &ConfigOptions::default(),
            )),
            Box::new(ToTimestampSecondsFunc::new_with_config(
                &ConfigOptions::default(),
            )),
        ];

        let mut nanos_builder = TimestampNanosecondArray::builder(2);
        let mut millis_builder = TimestampMillisecondArray::builder(2);
        let mut micros_builder = TimestampMicrosecondArray::builder(2);
        let mut sec_builder = TimestampSecondArray::builder(2);

        nanos_builder.append_value(1599572549190850000);
        millis_builder.append_value(1599572549190);
        micros_builder.append_value(1599572549190850);
        sec_builder.append_value(1599572549);

        let nanos_timestamps =
            Arc::new(nanos_builder.finish().with_timezone("UTC")) as ArrayRef;
        let millis_timestamps =
            Arc::new(millis_builder.finish().with_timezone("UTC")) as ArrayRef;
        let micros_timestamps =
            Arc::new(micros_builder.finish().with_timezone("UTC")) as ArrayRef;
        let sec_timestamps =
            Arc::new(sec_builder.finish().with_timezone("UTC")) as ArrayRef;

        let arrays = &[
            ColumnarValue::Array(Arc::clone(&nanos_timestamps)),
            ColumnarValue::Array(Arc::clone(&millis_timestamps)),
            ColumnarValue::Array(Arc::clone(&micros_timestamps)),
            ColumnarValue::Array(Arc::clone(&sec_timestamps)),
        ];

        for udf in &udfs {
            for array in arrays {
                let rt = udf.return_type(&[array.data_type()]).unwrap();
                let arg_field = Field::new("arg", array.data_type().clone(), true).into();
                assert!(matches!(rt, Timestamp(_, None)));
                let args = ScalarFunctionArgs {
                    args: vec![array.clone()],
                    arg_fields: vec![arg_field],
                    number_rows: 4,
                    return_field: Field::new("f", rt, true).into(),
                    config_options: Arc::new(ConfigOptions::default()),
                };
                let res = udf
                    .invoke_with_args(args)
                    .expect("that to_timestamp parsed values without error");
                let ColumnarValue::Array(array) = res else {
                    panic!("Expected a columnar array")
                };
                let ty = array.data_type();
                assert!(matches!(ty, Timestamp(_, None)));
            }
        }

        let mut nanos_builder = TimestampNanosecondArray::builder(2);
        let mut millis_builder = TimestampMillisecondArray::builder(2);
        let mut micros_builder = TimestampMicrosecondArray::builder(2);
        let mut sec_builder = TimestampSecondArray::builder(2);
        let mut i64_builder = Int64Array::builder(2);

        nanos_builder.append_value(1599572549190850000);
        millis_builder.append_value(1599572549190);
        micros_builder.append_value(1599572549190850);
        sec_builder.append_value(1599572549);
        i64_builder.append_value(1599572549);

        let nanos_timestamps = Arc::new(nanos_builder.finish()) as ArrayRef;
        let millis_timestamps = Arc::new(millis_builder.finish()) as ArrayRef;
        let micros_timestamps = Arc::new(micros_builder.finish()) as ArrayRef;
        let sec_timestamps = Arc::new(sec_builder.finish()) as ArrayRef;
        let i64_timestamps = Arc::new(i64_builder.finish()) as ArrayRef;

        let arrays = &[
            ColumnarValue::Array(Arc::clone(&nanos_timestamps)),
            ColumnarValue::Array(Arc::clone(&millis_timestamps)),
            ColumnarValue::Array(Arc::clone(&micros_timestamps)),
            ColumnarValue::Array(Arc::clone(&sec_timestamps)),
            ColumnarValue::Array(Arc::clone(&i64_timestamps)),
        ];

        for udf in &udfs {
            for array in arrays {
                let rt = udf.return_type(&[array.data_type()]).unwrap();
                assert!(matches!(rt, Timestamp(_, None)));
                let arg_field = Field::new("arg", array.data_type().clone(), true).into();
                let args = ScalarFunctionArgs {
                    args: vec![array.clone()],
                    arg_fields: vec![arg_field],
                    number_rows: 5,
                    return_field: Field::new("f", rt, true).into(),
                    config_options: Arc::new(ConfigOptions::default()),
                };
                let res = udf
                    .invoke_with_args(args)
                    .expect("that to_timestamp parsed values without error");
                let ColumnarValue::Array(array) = res else {
                    panic!("Expected a columnar array")
                };
                let ty = array.data_type();
                assert!(matches!(ty, Timestamp(_, None)));
            }
        }
    }

    #[test]
    fn test_to_timestamp_arg_validation() {
        let mut date_string_builder = StringBuilder::with_capacity(2, 1024);
        date_string_builder.append_value("2020-09-08T13:42:29.19085Z");

        let data = date_string_builder.finish();

        let funcs: Vec<(ScalarFunctionImplementation, TimeUnit)> = vec![
            (Arc::new(to_timestamp), Nanosecond),
            (Arc::new(to_timestamp_micros), Microsecond),
            (Arc::new(to_timestamp_millis), Millisecond),
            (Arc::new(to_timestamp_nanos), Nanosecond),
            (Arc::new(to_timestamp_seconds), Second),
        ];

        let mut nanos_builder = TimestampNanosecondArray::builder(2);
        let mut millis_builder = TimestampMillisecondArray::builder(2);
        let mut micros_builder = TimestampMicrosecondArray::builder(2);
        let mut sec_builder = TimestampSecondArray::builder(2);

        nanos_builder.append_value(1599572549190850000);
        millis_builder.append_value(1599572549190);
        micros_builder.append_value(1599572549190850);
        sec_builder.append_value(1599572549);

        // the test helpers above configure "UTC" as the execution timezone
        let nanos_expected = nanos_builder.finish().with_timezone("UTC");
        let millis_expected = millis_builder.finish().with_timezone("UTC");
        let micros_expected = micros_builder.finish().with_timezone("UTC");
        let sec_expected = sec_builder.finish().with_timezone("UTC");

        let nanos_expected_timestamps = &nanos_expected as &dyn Array;
        let millis_expected_timestamps = &millis_expected as &dyn Array;
        let micros_expected_timestamps = &micros_expected as &dyn Array;
        let sec_expected_timestamps = &sec_expected as &dyn Array;

        for (func, time_unit) in funcs {
            // test UTF8
            let string_array = [
                ColumnarValue::Array(Arc::new(data.clone()) as ArrayRef),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("%s".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("%c".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("%+".to_string()))),
            ];
            let parsed_timestamps = func(&string_array)
                .expect("that to_timestamp with format args parsed values without error");
            if let ColumnarValue::Array(parsed_array) = parsed_timestamps {
                assert_eq!(parsed_array.len(), 1);
                match time_unit {
                    Nanosecond => {
                        assert_eq!(nanos_expected_timestamps, parsed_array.as_ref())
                    }
                    Millisecond => {
                        assert_eq!(millis_expected_timestamps, parsed_array.as_ref())
                    }
                    Microsecond => {
                        assert_eq!(micros_expected_timestamps, parsed_array.as_ref())
                    }
                    Second => {
                        assert_eq!(sec_expected_timestamps, parsed_array.as_ref())
                    }
                }
            } else {
                panic!("Expected a columnar array")
            }

            // test LargeUTF8
            let string_array = [
                ColumnarValue::Array(Arc::new(data.clone()) as ArrayRef),
                ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some("%s".to_string()))),
                ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some("%c".to_string()))),
                ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some("%+".to_string()))),
            ];
            let parsed_timestamps = func(&string_array)
                .expect("that to_timestamp with format args parsed values without error");
            if let ColumnarValue::Array(parsed_array) = parsed_timestamps {
                assert_eq!(parsed_array.len(), 1);
                assert!(matches!(
                    parsed_array.data_type(),
                    Timestamp(_, Some(tz)) if tz.as_ref() == "UTC"
                ));

                match time_unit {
                    Nanosecond => {
                        assert_eq!(nanos_expected_timestamps, parsed_array.as_ref())
                    }
                    Millisecond => {
                        assert_eq!(millis_expected_timestamps, parsed_array.as_ref())
                    }
                    Microsecond => {
                        assert_eq!(micros_expected_timestamps, parsed_array.as_ref())
                    }
                    Second => {
                        assert_eq!(sec_expected_timestamps, parsed_array.as_ref())
                    }
                }
            } else {
                panic!("Expected a columnar array")
            }

            // test other types
            let string_array = [
                ColumnarValue::Array(Arc::new(data.clone()) as ArrayRef),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(1))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(2))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(3))),
            ];

            let expected = "Unsupported data type Int32 for function".to_string();
            let actual = func(&string_array).unwrap_err().to_string();
            assert_contains!(actual, expected);

            // test other types
            let string_array = [
                ColumnarValue::Array(Arc::new(data.clone()) as ArrayRef),
                ColumnarValue::Array(Arc::new(PrimitiveArray::<Int64Type>::new(
                    vec![1i64].into(),
                    None,
                )) as ArrayRef),
            ];

            let expected = "Unsupported data type".to_string();
            let actual = func(&string_array).unwrap_err().to_string();
            assert_contains!(actual, expected);
        }
    }

    #[test]
    fn test_decimal_to_nanoseconds_negative_scale() {
        // scale -2: internal value 5 represents 5 * 10^2 = 500 seconds
        let nanos = decimal_to_timestamp_units(5, -2, Nanosecond).unwrap();
        assert_eq!(nanos, 500_000_000_000); // 500 seconds in nanoseconds

        // scale -1: internal value 10 represents 10 * 10^1 = 100 seconds
        let nanos = decimal_to_timestamp_units(10, -1, Nanosecond).unwrap();
        assert_eq!(nanos, 100_000_000_000);

        // scale 0: internal value 5 represents 5 seconds
        let nanos = decimal_to_timestamp_units(5, 0, Nanosecond).unwrap();
        assert_eq!(nanos, 5_000_000_000);

        // scale 3: internal value 1500 represents 1.5 seconds
        let nanos = decimal_to_timestamp_units(1500, 3, Nanosecond).unwrap();
        assert_eq!(nanos, 1_500_000_000);
    }

    /// `to_timestamp(arg)` with `datafusion.execution.default_timestamp_unit = setting`,
    /// as the type and the number of units since the epoch.
    fn to_timestamp_with_unit(
        setting: &str,
        arg: ScalarValue,
    ) -> Result<(DataType, Option<i64>)> {
        let config = config_with_unit(setting);
        let udf = ToTimestampFunc::new_with_config(&config);
        let return_type = udf.return_type(&[arg.data_type()])?;
        let result = udf.invoke_with_args(ScalarFunctionArgs {
            arg_fields: vec![Field::new("arg", arg.data_type(), true).into()],
            args: vec![ColumnarValue::Scalar(arg)],
            number_rows: 1,
            return_field: Field::new("f", return_type.clone(), true).into(),
            config_options: Arc::new(config),
        })?;
        let ColumnarValue::Scalar(result) = result else {
            panic!("expected a scalar");
        };
        assert_eq!(result.data_type(), return_type, "{setting}");
        let ScalarValue::Int64(units) = result.cast_to(&Int64)? else {
            panic!("expected an Int64");
        };
        Ok((return_type, units))
    }

    #[test]
    fn to_timestamp_default_unit_string_numeric_and_decimal() -> Result<()> {
        let utf8 = |s: &str| ScalarValue::Utf8(Some(s.to_string()));
        // (input, expected units for s, ms, us and ns)
        let cases = [
            // strings are parsed into the unit, digits finer than it are dropped
            (
                utf8("2020-01-01T00:00:01.123456789"),
                [1_577_836_801, 1_577_836_801_123, 1_577_836_801_123_456]
                    .into_iter()
                    .map(Some)
                    .chain([Some(1_577_836_801_123_456_789)])
                    .collect::<Vec<_>>(),
            ),
            // before the epoch, toward zero like `to_timestamp_{seconds,millis,micros}`
            (
                utf8("1969-12-31T23:59:59.5"),
                vec![Some(0), Some(-500), Some(-500_000), Some(-500_000_000)],
            ),
            // the sentinels are only out of range in nanoseconds
            (
                utf8("9999-12-31"),
                vec![
                    Some(253_402_214_400),
                    Some(253_402_214_400_000),
                    Some(253_402_214_400_000_000),
                    None,
                ],
            ),
            (
                utf8("0001-01-01"),
                vec![
                    Some(-62_135_596_800),
                    Some(-62_135_596_800_000),
                    Some(-62_135_596_800_000_000),
                    None,
                ],
            ),
            // integers are seconds
            (
                ScalarValue::Int64(Some(1_700_000_000)),
                vec![
                    Some(1_700_000_000),
                    Some(1_700_000_000_000),
                    Some(1_700_000_000_000_000),
                    Some(1_700_000_000_000_000_000),
                ],
            ),
            (
                ScalarValue::Int32(Some(-1)),
                vec![
                    Some(-1),
                    Some(-1_000),
                    Some(-1_000_000),
                    Some(-1_000_000_000),
                ],
            ),
            // floats are seconds with a fraction, truncated toward zero
            (
                ScalarValue::Float64(Some(1.5)),
                vec![Some(1), Some(1_500), Some(1_500_000), Some(1_500_000_000)],
            ),
            (
                ScalarValue::Float64(Some(-1.5)),
                vec![
                    Some(-1),
                    Some(-1_500),
                    Some(-1_500_000),
                    Some(-1_500_000_000),
                ],
            ),
            (
                ScalarValue::Float32(Some(0.25)),
                vec![Some(0), Some(250), Some(250_000), Some(250_000_000)],
            ),
            // decimals are seconds too
            (
                ScalarValue::Decimal128(Some(1_123_456_789), 20, 9),
                vec![Some(1), Some(1_123), Some(1_123_456), Some(1_123_456_789)],
            ),
            (
                ScalarValue::Decimal128(Some(-1_123_456_789), 20, 9),
                vec![
                    Some(-1),
                    Some(-1_123),
                    Some(-1_123_456),
                    Some(-1_123_456_789),
                ],
            ),
            (
                ScalarValue::Decimal128(None, 20, 9),
                vec![None, None, None, None],
            ),
            // out of range of nanoseconds, in range of the others
            (
                ScalarValue::Int64(Some(9_223_372_037)),
                vec![
                    Some(9_223_372_037),
                    Some(9_223_372_037_000),
                    Some(9_223_372_037_000_000),
                    None,
                ],
            ),
        ];
        let units = [
            ("s", Second),
            ("ms", Millisecond),
            ("us", Microsecond),
            ("ns", Nanosecond),
        ];
        for (input, expected) in cases {
            for ((setting, unit), expected) in units.into_iter().zip(expected) {
                let actual = to_timestamp_with_unit(setting, input.clone());
                match (actual, expected) {
                    (Ok((data_type, value)), Some(expected)) => {
                        assert_eq!(data_type, Timestamp(unit, None));
                        assert_eq!(value, Some(expected), "{input:?} with {setting}");
                    }
                    // a value out of range is an error, as it has always been
                    (Err(_), None) => {}
                    // NULL
                    (Ok((data_type, value)), None) if input.is_null() => {
                        assert_eq!(data_type, Timestamp(unit, None));
                        assert_eq!(value, None);
                    }
                    (actual, expected) => {
                        panic!("{input:?} with {setting}: {actual:?}, {expected:?}")
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn to_timestamp_default_unit_null_and_timestamp_input() -> Result<()> {
        for (setting, unit) in [("s", Second), ("us", Microsecond), ("ns", Nanosecond)] {
            let (data_type, value) = to_timestamp_with_unit(setting, ScalarValue::Null)?;
            assert_eq!((data_type, value), (Timestamp(unit, None), None));

            // A timestamp is converted to the unit, as before
            let (data_type, value) = to_timestamp_with_unit(
                setting,
                ScalarValue::TimestampMillisecond(Some(1_500), None),
            )?;
            let expected = 1_500 * units_per_second(unit) / 1_000;
            assert_eq!((data_type, value), (Timestamp(unit, None), Some(expected)));
        }
        Ok(())
    }

    #[test]
    fn to_timestamp_default_unit_formats_and_arrays() -> Result<()> {
        let config = config_with_unit("us");
        let udf = ToTimestampFunc::new_with_config(&config);
        let args = |args: Vec<ColumnarValue>| ScalarFunctionArgs {
            arg_fields: args
                .iter()
                .map(|a| Field::new("arg", a.data_type(), true).into())
                .collect(),
            args,
            number_rows: 2,
            return_field: Field::new("f", Timestamp(Microsecond, None), true).into(),
            config_options: Arc::new(config.clone()),
        };

        // strings with a format
        let ColumnarValue::Array(array) = udf.invoke_with_args(args(vec![
            ColumnarValue::Array(Arc::new(StringArray::from(vec![
                Some("01/02/9999 03:04:05.123456789"),
                None,
            ]))),
            ColumnarValue::Scalar(ScalarValue::from("%m/%d/%Y %H:%M:%S%.f")),
        ]))?
        else {
            panic!("expected an array");
        };
        let array = array.as_primitive::<TimestampMicrosecondType>();
        assert_eq!(array.value(0), 253_370_862_245_123_456);
        assert!(array.is_null(1));

        // floats
        let ColumnarValue::Array(array) =
            udf.invoke_with_args(args(vec![ColumnarValue::Array(Arc::new(
                Float64Array::from(vec![Some(1.000_000_9), Some(-2.5)]),
            ))]))?
        else {
            panic!("expected an array");
        };
        let array = array.as_primitive::<TimestampMicrosecondType>();
        assert_eq!(array.values().to_vec(), vec![1_000_000, -2_500_000]);

        // decimals
        let decimals = Decimal128Array::from(vec![Some(12_345), None])
            .with_precision_and_scale(10, 3)?;
        let ColumnarValue::Array(array) =
            udf.invoke_with_args(args(vec![ColumnarValue::Array(Arc::new(decimals))]))?
        else {
            panic!("expected an array");
        };
        let array = array.as_primitive::<TimestampMicrosecondType>();
        assert_eq!(array.value(0), 12_345_000);
        assert!(array.is_null(1));
        Ok(())
    }

    #[test]
    fn to_timestamp_default_unit_overflow_names_the_unit() {
        let value = i128::MAX;
        for (unit, name) in [
            (Second, "seconds"),
            (Millisecond, "milliseconds"),
            (Microsecond, "microseconds"),
            (Nanosecond, "nanoseconds"),
        ] {
            // 10^-scale seconds per unit of value: out of range of an i64 in any unit
            let err = decimal_to_timestamp_units(value, 0, unit)
                .unwrap_err()
                .to_string();
            assert_contains!(err, format!("overflows timestamp {name}"));
        }
        // The suffixed functions never read the setting
        let config = config_with_unit("us");
        assert_eq!(
            ToTimestampNanosFunc::new_with_config(&config)
                .return_type(&[Utf8])
                .unwrap(),
            Timestamp(Nanosecond, None)
        );
        assert_eq!(
            ToTimestampSecondsFunc::new_with_config(&config)
                .return_type(&[Utf8])
                .unwrap(),
            Timestamp(Second, None)
        );
    }
}
