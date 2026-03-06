"""Custom exceptions for dataGenie."""


class DataGenieError(Exception):
    """Base exception for all dataGenie errors."""


class IngestionError(DataGenieError):
    """Error during data ingestion (parsing, normalization)."""


class UnsupportedFormatError(IngestionError):
    """File format not supported."""


class DatasetNotFoundError(DataGenieError):
    """Dataset not found in storage."""


class LLMError(DataGenieError):
    """Error communicating with LLM provider."""


class LLMProviderUnavailableError(LLMError):
    """No LLM provider is configured or reachable."""


class SQLExecutionError(DataGenieError):
    """Error executing generated SQL query."""


class ExportError(DataGenieError):
    """Error generating export (chart, report, data)."""


class AgentError(DataGenieError):
    """Error in agentic processing (ReAct loop, tool execution)."""


class ToolExecutionError(AgentError):
    """Error executing an agent tool."""


class DatabaseConnectionError(DataGenieError):
    """Error connecting to external database."""
