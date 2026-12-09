import { Component, type ReactNode } from "react";

// A failed panel shows its error; the rest of the window stays usable

type Props = { name: string; children: ReactNode };
type State = { error: string };

export class PanelBoundary extends Component<Props, State> {
  state: State = { error: "" };

  static getDerivedStateFromError(error: unknown): State {
    return { error: error instanceof Error ? error.message : String(error) };
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="px-8 py-6 text-[13px] text-slate">
        The {this.props.name} stopped on an error: {this.state.error}.{" "}
        <button type="button" onClick={() => this.setState({ error: "" })} className="text-azure-deep hover:underline">
          Open again
        </button>
      </div>
    );
  }
}
