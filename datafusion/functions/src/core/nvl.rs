// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use crate::core::coalesce::CoalesceFunc;
use arrow::datatypes::{DataType, Field, FieldRef, TimeUnit};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, utils::take_function_args};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::type_coercion::functions::fields_with_udf;
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;

#[user_doc(
    doc_section(label = "Conditional Functions"),
    description = "Returns _expression2_ if _expression1_ is NULL otherwise it returns _expression1_ and _expression2_ is not evaluated. This function can be used to substitute a default value for NULL values.",
    syntax_example = "nvl(expression1, expression2)",
    sql_example = r#"```sql
> select nvl(null, 'a');
+---------------------+
| nvl(NULL,Utf8("a")) |
+---------------------+
| a                   |
+---------------------+
> select nvl('b', 'a');
+--------------------------+
| nvl(Utf8("b"),Utf8("a")) |
+--------------------------+
| b                        |
+--------------------------+
```
"#,
    argument(
        name = "expression1",
        description = "Expression to return if not null. Can be a constant, column, or function, and any combination of operators."
    ),
    argument(
        name = "expression2",
        description = "Expression to return if expr1 is null. Can be a constant, column, or function, and any combination of operators."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct NVLFunc {
    coalesce: CoalesceFunc,
    aliases: Vec<String>,
}

/// Argument types that keep nvl's original coercion, ordered from least to
/// most informative. Other argument types are coerced the way coalesce does,
/// falling back to the original coercion when coalesce cannot unify them.
static SUPPORTED_NVL_TYPES: &[DataType] = &[
    DataType::Boolean,
    DataType::UInt8,
    DataType::UInt16,
    DataType::UInt32,
    DataType::UInt64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Float32,
    DataType::Float64,
    DataType::Utf8View,
    DataType::Utf8,
    DataType::LargeUtf8,
];

/// nvl's original coercion: both arguments become the first type in
/// [`SUPPORTED_NVL_TYPES`] that both can be coerced to.
fn uniform_coercion(arg_types: &[DataType]) -> Result<Vec<DataType>> {
    let uniform = ScalarUDF::new_from_impl(CoalesceFunc {
        signature: Signature::uniform(
            2,
            SUPPORTED_NVL_TYPES.to_vec(),
            Volatility::Immutable,
        ),
        default_timestamp_unit: TimeUnit::Nanosecond,
    });
    let fields: Vec<FieldRef> = arg_types
        .iter()
        .map(|t| Arc::new(Field::new("", t.clone(), true)))
        .collect();
    Ok(fields_with_udf(&fields, &uniform)?
        .iter()
        .map(|f| f.data_type().clone())
        .collect())
}

impl Default for NVLFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl NVLFunc {
    pub fn new() -> Self {
        Self::new_with_config(&ConfigOptions::default())
    }

    /// Coerces as [`CoalesceFunc::new_with_config`] does: a string next to a timestamp
    /// follows `datafusion.execution.default_timestamp_unit`. `ifnull` is an alias.
    pub fn new_with_config(config: &ConfigOptions) -> Self {
        Self {
            coalesce: CoalesceFunc::new_with_config(config),
            aliases: vec![String::from("ifnull")],
        }
    }
}

impl ScalarUDFImpl for NVLFunc {
    fn name(&self) -> &str {
        "nvl"
    }

    fn signature(&self) -> &Signature {
        &self.coalesce.signature
    }

    /// `None` when the setting is the one the function has, so that an unrelated `SET`
    /// does not register it (or its alias `ifnull`) again over a function of the same
    /// name that a user or crate replaced.
    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let updated = Self::new_with_config(config);
        (updated != *self).then(|| updated.into())
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        self.coalesce.return_type(arg_types)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        self.coalesce.return_field_from_args(args)
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        self.coalesce.simplify(args, info)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        self.coalesce.invoke_with_args(args)
    }

    fn conditional_arguments<'a>(
        &self,
        args: &'a [Expr],
    ) -> Option<(Vec<&'a Expr>, Vec<&'a Expr>)> {
        self.coalesce.conditional_arguments(args)
    }

    fn short_circuits(&self) -> bool {
        self.coalesce.short_circuits()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [_, _] = take_function_args(self.name(), arg_types)?;

        // Preserve accepted pairs: (Int8, UInt64) stays Float32, and
        // (Int64, Boolean) stays Utf8View instead of being rejected by COALESCE.
        let listed = arg_types
            .iter()
            .all(|t| t.is_null() || SUPPORTED_NVL_TYPES.contains(t));
        if !listed && let Ok(coerced) = self.coalesce.coerce_types(arg_types) {
            return Ok(coerced);
        }

        uniform_coercion(arg_types)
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
    use arrow::datatypes::DataType;

    #[test]
    fn rejects_wrong_argument_counts_through_public_udf() {
        let nvl = crate::core::nvl();
        for count in [0, 1, 3, 4, 8] {
            let error = nvl.coerce_types(&vec![DataType::Int64; count]).unwrap_err();
            assert_eq!(
                error.strip_backtrace(),
                format!(
                    "Execution error: nvl function requires 2 arguments, got {count}"
                )
            );
        }
        assert_eq!(
            nvl.coerce_types(&[DataType::Int64, DataType::Int64])
                .unwrap(),
            vec![DataType::Int64, DataType::Int64]
        );
    }

    fn config_with_unit(unit: &str) -> ConfigOptions {
        let mut config = ConfigOptions::default();
        config
            .set("datafusion.execution.default_timestamp_unit", unit)
            .unwrap();
        config
    }

    #[test]
    fn coerces_a_string_next_to_a_timestamp_by_the_setting() {
        let micros = DataType::Timestamp(TimeUnit::Microsecond, None);
        let types = [micros.clone(), DataType::Utf8];

        // With `ns` it falls back to a string, as it always has
        let nvl = NVLFunc::new();
        assert_eq!(
            nvl.coerce_types(&types).unwrap(),
            vec![DataType::Utf8View; 2]
        );
        // With another unit the string is a timestamp of the unit of the other
        // argument, like `coalesce`, and so is `ifnull`, which is an alias
        for unit in ["s", "ms", "us"] {
            let nvl = NVLFunc::new_with_config(&config_with_unit(unit));
            assert_eq!(nvl.coerce_types(&types).unwrap(), vec![micros.clone(); 2]);
            assert_eq!(
                nvl.coerce_types(&[DataType::Utf8, micros.clone()]).unwrap(),
                vec![micros.clone(); 2]
            );
            assert_eq!(nvl.aliases(), ["ifnull"]);
            // what is not a timestamp is as it was
            assert_eq!(
                nvl.coerce_types(&[DataType::Int64, DataType::Int64])
                    .unwrap(),
                vec![DataType::Int64; 2]
            );
        }
        // an unrelated setting leaves the function and its alias alone
        let mut config = ConfigOptions::default();
        config.execution.time_zone = Some("+05:30".parse().unwrap());
        assert!(NVLFunc::new().with_updated_config(&config).is_none());
        assert!(
            NVLFunc::new()
                .with_updated_config(&config_with_unit("us"))
                .is_some()
        );
    }
}
