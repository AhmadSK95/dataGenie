"use client";

import { useState } from "react";
import { Database, Loader2, ChevronRight } from "lucide-react";
import {
  connectDatabase,
  importFromDatabase,
  type DatabaseConnectResponse,
} from "@/lib/api";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";

interface DatabaseConnectProps {
  open: boolean;
  onClose: () => void;
  onImportStarted: (datasetId: string) => void;
}

export function DatabaseConnect({ open, onClose, onImportStarted }: DatabaseConnectProps) {
  const [connectionString, setConnectionString] = useState("");
  const [dbType, setDbType] = useState("postgresql");
  const [name, setName] = useState("");
  const [connecting, setConnecting] = useState(false);
  const [importing, setImporting] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [schema, setSchema] = useState<DatabaseConnectResponse | null>(null);

  async function handleConnect() {
    setConnecting(true);
    setError(null);
    try {
      const result = await connectDatabase({
        connection_string: connectionString,
        db_type: dbType,
        name: name || undefined,
      });
      setSchema(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Connection failed");
    } finally {
      setConnecting(false);
    }
  }

  async function handleImport(tableName: string) {
    if (!schema) return;
    setImporting(tableName);
    setError(null);
    try {
      const result = await importFromDatabase({
        connection_id: schema.connection_id,
        tables: [tableName],
        dataset_name: tableName,
      });
      onImportStarted(result.dataset_id);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Import failed");
    } finally {
      setImporting(null);
    }
  }

  return (
    <Dialog open={open} onOpenChange={(v) => !v && onClose()}>
      <DialogContent className="max-w-lg max-h-[80vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Database size={18} />
            Connect Database
          </DialogTitle>
        </DialogHeader>

        <div className="space-y-4">
          <div className="space-y-2">
            <label className="text-sm font-medium">Database Type</label>
            <Select value={dbType} onValueChange={setDbType}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="postgresql">PostgreSQL</SelectItem>
                <SelectItem value="mysql">MySQL</SelectItem>
                <SelectItem value="sqlite">SQLite</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-2">
            <label className="text-sm font-medium">Connection String</label>
            <Textarea
              value={connectionString}
              onChange={(e) => setConnectionString(e.target.value)}
              placeholder="postgresql://user:pass@host:5432/dbname"
              rows={2}
              className="font-mono text-sm resize-none"
            />
          </div>

          <div className="space-y-2">
            <label className="text-sm font-medium">Name (optional)</label>
            <Input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="My Database"
            />
          </div>

          {error && (
            <div className="p-3 rounded-lg bg-destructive/10 text-destructive text-sm">
              {error}
            </div>
          )}

          {!schema && (
            <Button
              onClick={handleConnect}
              disabled={connecting || !connectionString}
              className="w-full"
            >
              {connecting ? (
                <>
                  <Loader2 size={16} className="animate-spin mr-2" />
                  Connecting...
                </>
              ) : (
                "Test & Connect"
              )}
            </Button>
          )}

          {/* Schema tree */}
          {schema && (
            <div className="space-y-2">
              <h3 className="font-medium text-sm text-muted-foreground">Available Tables</h3>
              {Object.entries(schema.schema.tables).map(([tableName, info]) => (
                <Card key={tableName} className="p-3">
                  <div className="flex items-center justify-between">
                    <div>
                      <p className="font-medium text-sm">{tableName}</p>
                      <p className="text-xs text-muted-foreground">
                        {info.row_count.toLocaleString()} rows &middot; {info.column_count} columns
                      </p>
                    </div>
                    <Button
                      size="sm"
                      onClick={() => handleImport(tableName)}
                      disabled={importing !== null}
                    >
                      {importing === tableName ? (
                        <Loader2 size={12} className="animate-spin mr-1" />
                      ) : (
                        <ChevronRight size={12} className="mr-1" />
                      )}
                      Import
                    </Button>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1">
                    {info.columns.map((col) => (
                      <Badge key={col.name} variant="secondary" className="text-[10px] font-mono">
                        {col.name}
                      </Badge>
                    ))}
                  </div>
                </Card>
              ))}
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
